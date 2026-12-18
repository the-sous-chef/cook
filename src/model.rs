//! Supervise a model from runtime preparation through process-group shutdown.
use std::{
    fs,
    io::Write,
    os::unix::fs::{FileExt, PermissionsExt},
    path::Path,
    time::Duration,
};

use anyhow::{Context, Result};
use tokio::{
    sync::watch,
    time::{Instant, interval, sleep_until, timeout, timeout_at},
};
use tokio_util::sync::CancellationToken;

use crate::{
    Config, artifacts,
    controller::Phase,
    engines::{Engine, Launch, Stage},
    gateway::{Backend, Servers},
    history::History,
    process::{Process, ProcessExit},
    recipe::Recipe,
    security,
};

pub(crate) struct Job<'a> {
    pub config: &'a Config,
    pub recipe: &'a Recipe,
    pub cancel: &'a CancellationToken,
    pub phase: &'a watch::Sender<Phase>,
    pub history: &'a History,
    pub hf_token: Option<String>,
}

pub(crate) async fn pull(job: Job<'_>) -> Result<()> {
    let Job {
        config,
        recipe,
        cancel,
        phase,
        history,
        hf_token,
    } = job;
    let log = config.log(&recipe.name);
    tokio::select! {
        biased;
        _ = cancel.cancelled() => anyhow::bail!("Model download cancelled"),
        result = timeout(recipe.engine.startup_timeout(), artifacts::acquire(recipe, &config.home, &log, phase, hf_token)) => {
            let snapshot = result.context("Model download timed out")??;
            history.pulled(recipe, &snapshot.path)?;
            phase.send_replace(Phase::Ready {cached:snapshot.cached});
            Ok(())
        },
    }
}

pub(crate) async fn run(job: Job<'_>, servers: &Servers, slot: usize) -> Result<()> {
    let Job {
        config,
        recipe,
        cancel,
        phase,
        history,
        hf_token,
    } = job;
    let engine = recipe.engine.as_ref();
    engine.check_platform()?;
    let deadline = Instant::now() + engine.startup_timeout();
    // One startup at a time. Established servers continue accepting requests,
    // and another startup cannot replace a victim during this retry loop.
    let startup = tokio::select! {
        _ = cancel.cancelled() => return Ok(()),
        lock = timeout_at(deadline, servers.startup.lock()) => lock.context("Timed out waiting to start model")?,
    };
    let log = config.log(&recipe.name);
    let runtime = engine
        .project()
        .prepare(&config.home, &log, cancel, deadline)
        .await?;
    engine.check_runtime(&runtime.directory)?;
    let snapshot = tokio::select! {
        _ = cancel.cancelled() => return Ok(()),
        result = timeout_at(deadline, artifacts::acquire(recipe, &config.home, &log, phase, hf_token)) => result.context("Model acquisition timed out")??,
    };
    if cancel.is_cancelled() {
        return Ok(());
    }
    let size = history.pulled(recipe, &snapshot.path)?;
    let mut output = security::private_file(&log, true)?;
    let (mut process, backend, _socket) = loop {
        if cancel.is_cancelled() {
            return Ok(());
        }
        anyhow::ensure!(Instant::now() < deadline, "Model startup timed out");
        let socket = EngineSocket::new(&config.engine_socket(slot))?;
        let launch = Launch {
            recipe,
            runtime: &runtime,
            snapshot: &snapshot.path,
            draft: snapshot.draft.as_deref(),
            socket: &socket.0,
            key: &security::random_key()?,
        };
        let offset = output.metadata()?.len();
        let error = match start(launch, &output, offset, phase, cancel, deadline).await {
            Ok((process, client)) => break (process, client, socket),
            Err(error) => error,
        };
        if !memory_failure(&error, &output, offset, engine) {
            return Err(error);
        }
        let error = error.context("Not enough memory to start the model");
        if !could_fit(size, physical_memory())
            || cancel.is_cancelled()
            || Instant::now() >= deadline
        {
            return Err(error);
        }
        let Some(victim) = servers.evict_idle().await else {
            return Err(error);
        };
        let _ = writeln!(
            output,
            "cook: Unloaded {victim} to free memory. Retrying {}",
            recipe.name
        );
        eprintln!("Unloaded {victim} to free memory for {}", recipe.name);
    };

    // Once ready, an engine exit is final. Only startup can trigger eviction.
    let stopped = servers.publish(backend, cancel);
    phase.send_replace(Phase::Ready { cached: false });
    drop(startup);
    let outcome = tokio::select! {
        _ = cancel.cancelled() => Ok(()),
        status = process.child.wait() => match status {
            Ok(status) => Err(ProcessExit::Engine(status).into()),
            Err(error) => Err(error.into()),
        },
    };
    servers.unpublish(&recipe.name);
    process.shutdown().await;
    let _ = stopped.send(());
    outcome
}

// One attempt owns its process group until it either becomes ready or stops.
async fn start(
    launch: Launch<'_>,
    output: &fs::File,
    offset: u64,
    phase: &watch::Sender<Phase>,
    cancel: &CancellationToken,
    deadline: Instant,
) -> Result<(Process, Backend)> {
    let engine = launch.recipe.engine.as_ref();
    let socket = launch.socket;
    let mut progress = Startup {
        stage: Stage::Starting(engine.name()),
        offset,
    };
    phase.send_replace(Phase::Engine(progress.stage));
    let client = Backend::new(
        socket,
        launch.key.to_owned(),
        launch.recipe.name.clone(),
        engine.name(),
        engine.readiness_path(),
    )?;
    let mut process = Process::spawn(engine.command(launch)?, output)
        .with_context(|| format!("Cannot launch {}", engine.name()))?;
    let result = tokio::select! {
        biased;
        _ = cancel.cancelled() => Err(anyhow::anyhow!("Model startup cancelled")),
        _ = sleep_until(deadline) => Err(anyhow::anyhow!("Timed out waiting for inference server readiness")),
        result = progress.wait(&mut process, &client, engine, output, phase, socket) => result,
    };
    if let Err(error) = result {
        process.shutdown().await;
        return Err(error);
    }
    Ok((process, client))
}

struct Startup {
    stage: Stage,
    offset: u64,
}

impl Startup {
    fn poll(&mut self, log: &fs::File, engine: &dyn Engine) -> Option<Stage> {
        // Bound work per health check and overlap reads so a marker split
        // across writes still matches. Missing output never blocks startup.
        let mut bytes = [0; 16 * 1024];
        let n = log.read_at(&mut bytes, self.offset).ok()?;
        self.offset += n.saturating_sub(64) as u64;
        let text = String::from_utf8_lossy(&bytes[..n]);
        let stage = engine.startup_stage(&text)?;
        if stage <= self.stage {
            return None;
        }
        self.stage = stage;
        Some(stage)
    }

    async fn wait(
        &mut self,
        process: &mut Process,
        client: &Backend,
        engine: &dyn Engine,
        output: &fs::File,
        phase: &watch::Sender<Phase>,
        socket: &Path,
    ) -> Result<()> {
        let mut tick = interval(Duration::from_millis(500));
        loop {
            tokio::select! {
                status = process.child.wait() => return Err(ProcessExit::Engine(status?).into()),
                _ = tick.tick() => {
                    if let Some(stage) = self.poll(output, engine) {
                        phase.send_replace(Phase::Engine(stage));
                    }
                    if client.healthy().await {
                        if let Some(status) = process.child.try_wait()? {
                            return Err(ProcessExit::Engine(status).into());
                        }
                        fs::set_permissions(socket, fs::Permissions::from_mode(0o600))?;
                        return Ok(());
                    }
                }
            }
        }
    }
}

// Only inspect this attempt's output, even on a quick exit before the first
// readiness poll. A signal or generic exit code alone isn't evidence of OOM.
fn memory_failure(error: &anyhow::Error, log: &fs::File, start: u64, engine: &dyn Engine) -> bool {
    if let Some(error) = error.downcast_ref::<std::io::Error>() {
        return error.kind() == std::io::ErrorKind::OutOfMemory;
    }
    if !matches!(error.downcast_ref::<ProcessExit>(), Some(ProcessExit::Engine(status)) if !status.success())
    {
        return false;
    }
    let Ok(end) = log.metadata().map(|m| m.len()) else {
        return false;
    };
    let offset = start.max(end.saturating_sub(64 * 1024));
    let mut bytes = vec![0; end.saturating_sub(offset) as usize];
    if log.read_exact_at(&mut bytes, offset).is_err() {
        return false;
    }
    let text = String::from_utf8_lossy(&bytes).to_ascii_lowercase();
    text.lines()
        .any(|line| line.trim_end().ends_with("memoryerror"))
        || [
            "out of memory",
            "outofmemoryerror",
            "insufficient memory",
            "not enough memory",
            "cannot allocate memory",
            "memoryerror:",
            "mtlcommandbuffererroroutofmemory",
            "std::bad_alloc",
        ]
        .iter()
        .any(|marker| text.contains(marker))
        || engine.memory_failure(&text)
}

fn physical_memory() -> Option<u64> {
    let output = std::process::Command::new("/usr/sbin/sysctl")
        .args(["-n", "hw.memsize"])
        .output()
        .ok()?;
    if !output.status.success() {
        return None;
    }
    std::str::from_utf8(&output.stdout)
        .ok()?
        .trim()
        .parse()
        .ok()
}

// A conservative retry gate, never an admission check. Disk size is only
// a proxy for the unified memory needed by the main and draft models.
fn could_fit(bytes: u64, total: Option<u64>) -> bool {
    total.is_some_and(|total| bytes > 0 && bytes < total)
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn retry_requires_a_plausible_fit_in_physical_memory() {
        assert!(could_fit(4096, Some(8192)));
        assert!(!could_fit(8192, Some(4096)));
        assert!(!could_fit(4096, None));
        assert!(!could_fit(0, Some(8192)));
    }

    #[test]
    fn retry_requires_memory_pressure_from_the_current_engine_attempt() {
        let home = tempfile::tempdir().unwrap();
        use std::{io::ErrorKind, os::unix::process::ExitStatusExt, process::ExitStatus};
        let exit = ProcessExit::Engine(ExitStatus::from_raw(1 << 8)).into();
        let no_memory = std::io::Error::from(ErrorKind::OutOfMemory).into();
        let missing = std::io::Error::from(ErrorKind::NotFound).into();
        for (model, diagnostic) in [
            (
                "qwen4",
                "Not enough free memory to start (12 GiB available)",
            ),
            (
                "lfm3",
                "Mitigations: close other applications to free memory (the startup probe saw paging)",
            ),
            ("lfm3", "MemoryError"),
            ("lfm3", "MPS backend out of memory"),
        ] {
            let recipe = Recipe::load(home.path(), &model.parse().unwrap()).unwrap();
            let mut log = tempfile::tempfile().unwrap();
            writeln!(log, "{diagnostic}").unwrap();
            let engine = recipe.engine.as_ref();
            assert!(memory_failure(&exit, &log, 0, engine));
            assert!(!memory_failure(&missing, &log, 0, engine));
            let next = log.metadata().unwrap().len();
            writeln!(log, "invalid model format").unwrap();
            assert!(!memory_failure(&exit, &log, next, engine));
            assert!(memory_failure(&no_memory, &log, next, engine));
        }
    }

    #[test]
    fn engine_progress_handles_split_writes_and_never_regresses() {
        let home = tempfile::tempdir().unwrap();
        let recipe = Recipe::load(home.path(), &crate::ModelName::lfm3()).unwrap();
        let engine = recipe.engine.as_ref();
        let mut log = tempfile::tempfile().unwrap();
        let mut startup = Startup {
            offset: 0,
            stage: Stage::Starting(engine.name()),
        };
        log.write_all(&[b'x'; 256]).unwrap();
        write!(log, "MLX-LM model loa").unwrap();
        assert_eq!(startup.poll(&log, engine), None);
        writeln!(log, "ded in 0.08s").unwrap();
        assert_eq!(startup.poll(&log, engine), Some(Stage::Cache));
        writeln!(log, "Resolved architecture: Lfm3ForCausalLM").unwrap();
        assert_eq!(startup.poll(&log, engine), None);
        writeln!(log, "Warming up model...\nStarting vLLM server on unix:").unwrap();
        assert_eq!(startup.poll(&log, engine), Some(Stage::Readiness));
        assert_eq!(startup.poll(&log, engine), None);
    }
}
