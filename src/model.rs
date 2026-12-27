//! Supervise a model from runtime preparation through process-group shutdown.
use std::{fs, os::unix::fs::PermissionsExt, path::Path, time::Duration};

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
    logs,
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
    recipe.check_platform()?;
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
    let (mut process, backend, _socket) = loop {
        if cancel.is_cancelled() {
            return Ok(());
        }
        anyhow::ensure!(Instant::now() < deadline, "Model startup timed out");
        let socket = EngineSocket::new(&config.engine_socket(slot), engine.project())?;
        let launch = Launch {
            recipe,
            runtime: &runtime,
            snapshot: &snapshot.path,
            draft: snapshot.draft.as_deref(),
            socket: &socket.0,
            key: &security::random_key()?,
        };
        let cursor = logs::Cursor::end(&log)?;
        let error = match start(launch, &log, cursor, phase, cancel, deadline).await {
            Ok((process, client)) => break (process, client, socket),
            Err(error) => error,
        };
        if !memory_failure(&error, &log, cursor, engine) {
            return Err(error);
        }
        let error = error.context("Not enough memory to start the model");
        // This retry heuristic only applies to a Mac's unified memory.
        if !cfg!(target_os = "macos")
            || !could_fit(size, crate::requirements::physical_memory())
            || cancel.is_cancelled()
            || Instant::now() >= deadline
        {
            return Err(error);
        }
        let Some(victim) = servers.evict_idle().await else {
            return Err(error);
        };
        let _ = logs::append(
            &log,
            format!(
                "cook: Unloaded {victim} to free memory. Retrying {}\n",
                recipe.name
            )
            .as_bytes(),
        );
        logs::server(format_args!(
            "Unloaded {victim} to free memory for {}",
            recipe.name
        ));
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
    output: &Path,
    cursor: logs::Cursor,
    phase: &watch::Sender<Phase>,
    cancel: &CancellationToken,
    deadline: Instant,
) -> Result<(Process, Backend)> {
    let engine = launch.recipe.engine.as_ref();
    let socket = launch.socket;
    let mut progress = Startup {
        stage: Stage::Starting(engine.name()),
        cursor,
        overlap: Vec::new(),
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
    cursor: logs::Cursor,
    overlap: Vec<u8>,
}

impl Startup {
    fn poll(&mut self, log: &Path, engine: &dyn Engine) -> Option<Stage> {
        // Bound work per health check and overlap reads so a marker split
        // across writes still matches. Missing output never blocks startup.
        self.cursor.copy(log, &mut self.overlap, 16 * 1024).ok()?;
        let stage = engine.startup_stage(&String::from_utf8_lossy(&self.overlap));
        self.overlap.drain(..self.overlap.len().saturating_sub(64));
        let stage = stage?;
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
        output: &Path,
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
fn memory_failure(
    error: &anyhow::Error,
    log: &Path,
    start: logs::Cursor,
    engine: &dyn Engine,
) -> bool {
    if let Some(error) = error.downcast_ref::<std::io::Error>() {
        return error.kind() == std::io::ErrorKind::OutOfMemory;
    }
    if !matches!(error.downcast_ref::<ProcessExit>(), Some(ProcessExit::Engine(status)) if !status.success())
    {
        return false;
    }
    let Ok(bytes) = start.tail(log, 64 * 1024) else {
        return false;
    };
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

// A conservative retry gate, never an admission check. Disk size is only
// a proxy for the unified memory needed by the main and draft models.
fn could_fit(bytes: u64, total: Option<u64>) -> bool {
    total.is_some_and(|total| bytes > 0 && bytes < total)
}

struct EngineSocket(std::path::PathBuf, Option<tempfile::TempDir>);

impl EngineSocket {
    fn new(path: &Path, project: crate::runtime::Project<'_>) -> Result<Self> {
        // A container needs a writable mount for its socket. Never mount the
        // controller's directory, which contains keys and other engine sockets.
        if matches!(project, crate::runtime::Project::Podman(_)) {
            let dir = tempfile::Builder::new()
                .prefix("e-")
                .permissions(fs::Permissions::from_mode(0o700))
                .tempdir_in(path.parent().context("Missing socket directory")?)?;
            return Ok(Self(dir.path().join("s"), Some(dir)));
        }
        match std::fs::remove_file(path) {
            Ok(()) => {}
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
            Err(error) => return Err(error).context("Cannot remove stale engine socket"),
        }
        Ok(Self(path.to_path_buf(), None))
    }
}

impl Drop for EngineSocket {
    fn drop(&mut self) {
        if self.1.is_none() {
            let _ = std::fs::remove_file(&self.0);
        }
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
            let log = home.path().join(format!("{model}.log"));
            let engine = recipe.engine.as_ref();
            let start = logs::Cursor::end(&log).unwrap();
            logs::append(&log, format!("{diagnostic}\n").as_bytes()).unwrap();
            assert!(memory_failure(&exit, &log, start, engine));
            assert!(!memory_failure(&missing, &log, start, engine));
            let next = logs::Cursor::end(&log).unwrap();
            logs::append(&log, b"invalid model format\n").unwrap();
            assert!(!memory_failure(&exit, &log, next, engine));
            assert!(memory_failure(&no_memory, &log, next, engine));
        }
    }

    #[test]
    fn engine_progress_handles_split_writes_and_never_regresses() {
        let home = tempfile::tempdir().unwrap();
        let recipe = Recipe::load(home.path(), &crate::ModelName::lfm3()).unwrap();
        let engine = recipe.engine.as_ref();
        let log = home.path().join("lfm3.log");
        let prefix = b"MLX-LM model loa";
        fs::File::create(&log)
            .unwrap()
            .set_len(10_000_000 - prefix.len() as u64)
            .unwrap();
        let mut startup = Startup {
            cursor: logs::Cursor::end(&log).unwrap(),
            overlap: Vec::new(),
            stage: Stage::Starting(engine.name()),
        };
        logs::append(&log, prefix).unwrap();
        assert_eq!(startup.poll(&log, engine), None);
        logs::append(&log, b"ded in 0.08s\n").unwrap();
        assert!(home.path().join("lfm3.log.1").exists());
        assert_eq!(startup.poll(&log, engine), Some(Stage::Cache));
        logs::append(&log, b"Resolved architecture: Lfm3ForCausalLM\n").unwrap();
        assert_eq!(startup.poll(&log, engine), None);
        logs::append(
            &log,
            b"Warming up model...\nStarting vLLM server on unix:\n",
        )
        .unwrap();
        assert_eq!(startup.poll(&log, engine), Some(Stage::Readiness));
        assert_eq!(startup.poll(&log, engine), None);
    }
}
