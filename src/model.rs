//! Supervise a model from runtime preparation through process-group shutdown.
use std::{
    fs,
    os::unix::fs::{FileExt, PermissionsExt},
    path::Path,
    time::Duration,
};

use anyhow::{Context, Result};
use tokio::{
    sync::watch,
    time::{Instant, interval, timeout_at},
};
use tokio_util::sync::CancellationToken;

use crate::{
    Config, artifacts,
    controller::Phase,
    engines::{Engine, Launch, Stage},
    gateway::Backend,
    history::History,
    process::{Process, ProcessExit},
    recipe::Recipe,
    security,
};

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
}

pub(crate) async fn run(
    config: &Config,
    recipe: &Recipe,
    cancel: &CancellationToken,
    phase: &watch::Sender<Phase>,
    backend: &watch::Sender<Option<Backend>>,
    history: &History,
) -> Result<()> {
    let engine = recipe.engine.as_ref();
    engine.check_platform()?;
    let deadline = Instant::now() + engine.startup_timeout();
    let log = config.log(&recipe.name);
    let runtime = engine
        .project()
        .prepare(&config.home, &log, cancel, deadline)
        .await?;
    engine.check_runtime(&runtime.directory)?;
    let snapshot = tokio::select! {
        _ = cancel.cancelled() => return Ok(()),
        result = timeout_at(deadline, artifacts::acquire(recipe, &config.home, &log, phase)) => result.context("Model acquisition timed out")??,
    };
    if cancel.is_cancelled() {
        return Ok(());
    }
    history.pulled(recipe, &snapshot.path)?;

    let starting = Stage::Starting(engine.name());
    phase.send_replace(Phase::Engine(starting));
    let socket = EngineSocket::new(&config.engine_socket())?;
    let engine_key = security::random_key()?;
    let command = engine.command(Launch {
        recipe,
        runtime: &runtime,
        snapshot: &snapshot.path,
        draft: snapshot.draft.as_deref(),
        socket: &socket.0,
        key: &engine_key,
    })?;
    let client = Backend::new(
        &socket.0,
        engine_key,
        recipe.name.clone(),
        engine.name(),
        engine.readiness_path(),
    )?;
    let output = security::private_file(&log, true)?;
    let mut startup = Startup {
        stage: starting,
        offset: output.metadata()?.len(),
    };
    let mut process = Process::spawn(command, &output)
        .with_context(|| format!("Cannot launch {}", engine.name()))?;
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
                if let Some(stage) = startup.poll(&output, engine) {
                    phase.send_replace(Phase::Engine(stage));
                }
                if client.healthy().await {
                    match process.child.try_wait() {
                        Ok(None) => {},
                        Ok(Some(status)) => break Err(ProcessExit::Engine(status).into()),
                        Err(error) => break Err(error.into()),
                    }
                    if let Err(error) = std::fs::set_permissions(&socket.0, std::fs::Permissions::from_mode(0o600)) {
                        break Err(error.into());
                    }
                    ready = true;
                    backend.send_replace(Some(client.clone()));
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

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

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
