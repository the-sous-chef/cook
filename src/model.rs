use std::{
    fmt, fs,
    os::unix::fs::{FileExt, PermissionsExt},
    path::Path,
    process::{ExitStatus, Stdio},
    time::Duration,
};

use anyhow::{Context, Result};
use tokio::{
    process::{Child, Command},
    sync::watch,
    time::{Instant, interval, sleep, timeout, timeout_at},
};
use tokio_util::sync::CancellationToken;

use crate::{
    Config, artifacts,
    controller::Phase,
    gateway::Backend,
    history::History,
    preflight,
    recipe::{Recipe, VLLM_PLUGINS},
    security,
};

#[derive(Debug)]
pub(crate) enum ProcessExit {
    Engine(ExitStatus),
    Setup(ExitStatus),
}

impl fmt::Display for ProcessExit {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Engine(_) => write!(f, "The engine exited unexpectedly"),
            Self::Setup(status) => write!(f, "Runtime preparation exited with {status}"),
        }
    }
}

impl std::error::Error for ProcessExit {}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug)]
pub(crate) enum EngineStage {
    Starting,
    Loading,
    Cache,
    Warmup,
    Readiness,
}

// vLLM Metal reports milestones. Only forward known stages so raw engine
// output stays out of the control socket.
struct Startup {
    stage: EngineStage,
    offset: u64,
}

impl Startup {
    fn poll(&mut self, log: &fs::File) -> Option<EngineStage> {
        // Bound work per health check and overlap reads so a marker split
        // across writes still matches. Missing output never blocks startup.
        let mut bytes = [0; 16 * 1024];
        let n = log.read_at(&mut bytes, self.offset).ok()?;
        self.offset += n.saturating_sub(64) as u64;
        let text = String::from_utf8_lossy(&bytes[..n]);
        let stage = if text.contains("Starting vLLM server on")
            || text.contains("Waiting for application startup")
            || text.contains("Application startup complete")
        {
            EngineStage::Readiness
        } else if text.contains("Warming up model") || text.contains("Model warm-up complete") {
            EngineStage::Warmup
        } else if text.contains("MLX-VLM model loaded in")
            || text.contains("MLX-LM model loaded in")
        {
            EngineStage::Cache
        } else if text.contains("Resolved architecture:")
            || text.contains("Initializing a V1 LLM engine")
        {
            EngineStage::Loading
        } else {
            return None;
        };
        if stage <= self.stage {
            return None;
        }
        self.stage = stage;
        Some(stage)
    }
}

pub(crate) async fn run(
    config: &Config,
    recipe: &Recipe,
    cancel: &CancellationToken,
    phase: &watch::Sender<Phase>,
    backend: &watch::Sender<Option<Backend>>,
    history: &History,
) -> Result<()> {
    recipe.check_platform()?;
    let deadline = Instant::now() + Duration::from_secs(recipe.server.startup_timeout_secs);
    let runtime = recipe.runtime_dir(&config.home);
    prepare(config, recipe, &runtime, cancel, deadline).await?;
    preflight::runtime(recipe, &runtime)?;
    let log = config.log(&recipe.name);
    let snapshot = tokio::select! {
        _ = cancel.cancelled() => return Ok(()),
        result = timeout_at(deadline, artifacts::acquire(recipe, &config.home, &log, phase)) => result.context("Model acquisition timed out")??,
    };
    if cancel.is_cancelled() {
        return Ok(());
    }
    let snapshot = snapshot.path;
    history.pulled(recipe, &snapshot)?;
    phase.send_replace(Phase::Engine(EngineStage::Starting));
    let socket = EngineSocket::new(&config.engine_socket())?;
    let engine_key = security::random_key()?;
    let engine = Backend::new(&socket.0, engine_key.clone(), recipe.name.clone())?;
    // The engine's offline cache follows the snapshot through removal,
    // including after an interrupted run.
    let hf_home = snapshot.join(artifacts::HF_DIRECTORY);
    let hub = hf_home.join("hub");
    security::private_dir(&hf_home)?;
    security::private_dir(&hub)?;
    let mut command = security::command(runtime.join(".venv/bin/python"));
    command
        .args(recipe.arguments(&socket.0, &snapshot))
        .env("VLLM_API_KEY", engine_key)
        .env("VLLM_PLUGINS", VLLM_PLUGINS)
        .env("VLLM_METAL_BACKEND", "mlx")
        .env("VLLM_SERVER_DEV_MODE", "0")
        .env("VLLM_ALLOW_RUNTIME_LORA_UPDATING", "0")
        .env("VLLM_HOST_IP", "127.0.0.1")
        .env("GLOO_SOCKET_IFNAME", "lo0")
        .env("PYTHONUNBUFFERED", "1")
        .env("HF_HOME", &hf_home)
        .env("HF_HUB_CACHE", hub)
        .env("HF_HUB_OFFLINE", "1")
        .env("TRANSFORMERS_OFFLINE", "1")
        .env("HF_HUB_DISABLE_TELEMETRY", "1")
        .env_remove("HF_TOKEN")
        .env_remove("HUGGING_FACE_HUB_TOKEN")
        .current_dir(&runtime);
    let output = security::private_file(&log, true)?;
    let mut startup = Startup {
        stage: EngineStage::Starting,
        offset: output.metadata()?.len(),
    };
    let mut process = Process::spawn(command, &output)?;
    let mut tick = interval(Duration::from_millis(500));
    let mut ready = false;
    let outcome = loop {
        tokio::select! {
            _ = cancel.cancelled() => break Ok(()),
            status = process.child.wait() => {
                break Err(match status {
                    Ok(status) => ProcessExit::Engine(status).into(),
                    Err(error) => error.into(),
                });
            }
            _ = tick.tick(), if !ready => {
                if Instant::now() >= deadline {
                    break Err(anyhow::anyhow!("Timed out waiting for inference server readiness"));
                }
                if let Some(stage) = startup.poll(&output) {
                    phase.send_replace(Phase::Engine(stage));
                }
                if engine.healthy().await {
                    match process.child.try_wait() {
                        Ok(None) => {},
                        Ok(Some(status)) => break Err(ProcessExit::Engine(status).into()),
                        Err(error) => break Err(error.into()),
                    }
                    if let Err(error) = std::fs::set_permissions(&socket.0, std::fs::Permissions::from_mode(0o600)) {
                        break Err(error.into());
                    }
                    ready = true;
                    backend.send_replace(Some(engine.clone()));
                    phase.send_replace(Phase::Ready { cached: false });
                }
            }
        }
    };
    backend.send_replace(None);
    process.shutdown().await;
    outcome
}

struct EngineSocket(std::path::PathBuf);

impl EngineSocket {
    fn new(path: &Path) -> Result<Self> {
        match std::fs::remove_file(path) {
            Ok(()) => {}
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
            Err(error) => return Err(error).context("Cannot remove stale engine socket"),
        }
        Ok(Self(path.to_path_buf()))
    }
}

impl Drop for EngineSocket {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

async fn prepare(
    config: &Config,
    recipe: &Recipe,
    runtime: &Path,
    cancel: &CancellationToken,
    deadline: Instant,
) -> Result<()> {
    security::private_dir(&config.home.join("runtimes"))?;
    security::private_dir(runtime)?;
    let manifest = runtime.join("pyproject.toml");
    let contents = recipe.project();
    if security::read(&manifest)?.as_deref() != Some(contents) {
        security::write(&manifest, contents)?;
    }
    let uv_config = runtime.join("uv.toml");
    security::write(&uv_config, &recipe.uv_config()?)?;
    // uv creates Python, .venv, and uv.lock locally from the cookbook entry.
    // Later starts reuse the lock and audit/repair the installed environment.
    let mut command = security::command("uv");
    if runtime.join("uv.lock").exists() {
        command.arg("sync").arg("--locked");
    } else {
        command.arg("sync");
    }
    command
        .args(["--managed-python", "--no-dev"])
        .arg("--config-file")
        .arg(&uv_config)
        .arg("--project")
        .arg(runtime)
        // Keep inherited uv settings from redirecting this runtime elsewhere.
        .env("UV_PROJECT_ENVIRONMENT", runtime.join(".venv"))
        .env_remove("HF_TOKEN")
        .env_remove("HUGGING_FACE_HUB_TOKEN")
        .env_remove("VIRTUAL_ENV")
        .current_dir(runtime);
    install_command(command, &config.log(&recipe.name), cancel, deadline).await?;
    anyhow::ensure!(
        runtime.join(".venv/bin/python").exists(),
        "uv did not create the runtime's Python executable"
    );
    Ok(())
}

async fn install_command(
    command: Command,
    log: &Path,
    cancel: &CancellationToken,
    deadline: Instant,
) -> Result<()> {
    let mut process = Process::spawn(command, &security::private_file(log, true)?)?;
    let result = tokio::select! {
        _ = cancel.cancelled() => Err(anyhow::anyhow!("Startup cancelled")),
        status = timeout_at(deadline, process.child.wait()) => match status {
            Ok(Ok(status)) if status.success() => Ok(()),
            Ok(Ok(status)) => Err(ProcessExit::Setup(status).into()),
            Ok(Err(error)) => Err(error.into()),
            Err(_) => Err(anyhow::anyhow!("Runtime preparation timed out")),
        }
    };
    process.shutdown().await;
    result
}

struct Process {
    child: Child,
    group: i32,
}

impl Process {
    fn spawn(mut command: Command, output: &fs::File) -> Result<Self> {
        command
            .stdin(Stdio::null())
            .stdout(output.try_clone()?)
            .stderr(output.try_clone()?)
            .process_group(0)
            .kill_on_drop(true);
        // vLLM binds its own Unix socket. Restrict it from its first creation,
        // including the interval before readiness lets us verify its mode.
        unsafe {
            command.pre_exec(|| {
                libc::umask(0o077);
                Ok(())
            });
        }
        let child = command
            .spawn()
            .context("Cannot launch process (is uv installed and on PATH?)")?;
        let group = child.id().context("Process has no PID")? as i32;
        Ok(Self { child, group })
    }

    fn signal(&self, signal: i32) {
        // A freshly spawned process group includes vLLM's worker processes.
        unsafe {
            libc::kill(-self.group, signal);
        }
    }

    async fn shutdown(&mut self) {
        self.signal(libc::SIGTERM);
        let _ = timeout(Duration::from_secs(10), async {
            let _ = self.child.wait().await;
            while unsafe { libc::kill(-self.group, 0) } == 0 {
                sleep(Duration::from_millis(50)).await;
            }
        })
        .await;
        self.signal(libc::SIGKILL);
        let _ = self.child.wait().await;
        self.group = 0;
    }
}

impl Drop for Process {
    fn drop(&mut self) {
        if self.group != 0 {
            self.signal(libc::SIGKILL);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    #[test]
    fn engine_progress_handles_split_writes_and_never_regresses() {
        let mut log = tempfile::tempfile().unwrap();
        let mut startup = Startup {
            offset: 0,
            stage: EngineStage::Starting,
        };
        log.write_all(&[b'x'; 256]).unwrap();
        write!(log, "MLX-LM model loa").unwrap();
        assert_eq!(startup.poll(&log), None);
        writeln!(log, "ded in 0.08s").unwrap();
        assert_eq!(startup.poll(&log), Some(EngineStage::Cache));
        writeln!(log, "Resolved architecture: Lfm3ForCausalLM").unwrap();
        assert_eq!(startup.poll(&log), None);
        writeln!(log, "Warming up model...\nStarting vLLM server on unix:").unwrap();
        assert_eq!(startup.poll(&log), Some(EngineStage::Readiness));
        assert_eq!(startup.poll(&log), None);
    }
}
