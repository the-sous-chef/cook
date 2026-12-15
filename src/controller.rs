use std::{fs, os::unix::fs::PermissionsExt, sync::Arc, time::Duration};

use anyhow::{Context, Result};
use fs2::FileExt;
use tokio::{
    io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader},
    net::{TcpListener, UnixListener, UnixStream},
    signal::unix::{SignalKind, signal},
    sync::{Mutex, watch},
    task::{JoinHandle, JoinSet},
    time::timeout,
};
use tokio_util::sync::CancellationToken;

use crate::{
    Config, ModelAction, ModelName, Request, Response, artifacts,
    gateway::{Backend, Gateway},
    history::History,
    lifetime::{Lifetime, Ttl},
    model,
    recipe::Recipe,
    security,
};

#[derive(Clone)]
pub(crate) enum Phase {
    Starting,
    Ready,
    Finished(String),
}

struct Instance {
    model: ModelName,
    source: String,
    revision: String,
    cancel: CancellationToken,
    task: JoinHandle<()>,
    phase: watch::Receiver<Phase>,
}

struct Jobs {
    running: Option<Instance>,
    pulling: Option<Instance>,
    backend: watch::Sender<Option<Backend>>,
}

struct State {
    jobs: Mutex<Jobs>,
    history: History,
    lifetime: Lifetime,
}

pub(crate) fn try_lock(config: &Config) -> Result<Option<fs::File>> {
    let lock = security::private_file(&config.home.join("controller.lock"), false)?;
    match lock.try_lock_exclusive() {
        Ok(()) => Ok(Some(lock)),
        Err(error) if error.kind() == std::io::ErrorKind::WouldBlock => Ok(None),
        Err(error) => Err(error).context("Cannot lock controller state"),
    }
}

pub(crate) async fn serve(config: Config, ttl: Ttl) -> Result<()> {
    config.create_home()?;
    let Some(lock) = try_lock(&config)? else {
        return Ok(());
    };
    match fs::remove_file(config.socket()) {
        Ok(()) => {}
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
        Err(error) => return Err(error).context("Cannot remove stale controller socket"),
    }
    // The server owns its API for its entire lifetime, even with no model loaded.
    let http = TcpListener::bind((std::net::Ipv4Addr::LOCALHOST, config.port))
        .await
        .with_context(|| {
            format!(
                "{} is unavailable; stop its server or set COOK_PORT",
                config.endpoint()
            )
        })?;
    let history = History::load(&config.home)?;
    history.refresh(&config.home)?;
    let (backend, receiver) = watch::channel(None);
    let lifetime = Lifetime::new(ttl);
    let state = Arc::new(State {
        jobs: Mutex::new(Jobs {
            running: None,
            pulling: None,
            backend,
        }),
        history: history.clone(),
        lifetime: lifetime.clone(),
    });
    let shutdown = CancellationToken::new();
    let api_shutdown = shutdown.clone();
    let router = Gateway::new(receiver, history, lifetime.clone()).router();
    let listener = UnixListener::bind(config.socket())?;
    fs::set_permissions(config.socket(), fs::Permissions::from_mode(0o600))?;
    let mut api = tokio::spawn(async move {
        axum::serve(http, router)
            .with_graceful_shutdown(api_shutdown.cancelled_owned())
            .await
    });
    let mut terminate = signal(SignalKind::terminate())?;
    let mut interrupt = signal(SignalKind::interrupt())?;
    let mut handlers = JoinSet::new();
    let result = loop {
        tokio::select! {
            _ = shutdown.cancelled() => break Ok(()),
            _ = terminate.recv() => break Ok(()),
            _ = interrupt.recv() => break Ok(()),
            _ = lifetime.expired() => {
                eprintln!("Cook idle timeout reached; shutting down");
                break Ok(());
            },
            // A stop request wakes both the API and this loop. Either may
            // observe the shutdown first.
            result = &mut api => match result {
                Ok(Ok(())) if shutdown.is_cancelled() => break Ok(()),
                _ => break Err(anyhow::anyhow!("Cook API server exited: {result:?}")),
            },
            accepted = listener.accept() => match accepted {
                Ok((stream, _)) => {
                    let config = config.clone();
                    let state = state.clone();
                    let shutdown = shutdown.clone();
                    handlers.spawn(async move {
                        if let Err(error) = handle(stream, config, state, shutdown).await {
                            eprintln!("Control request: {error:#}");
                        }
                    });
                },
                Err(error) => break Err(error.into()),
            },
            Some(_) = handlers.join_next() => {},
        }
    };
    drop(listener);
    shutdown.cancel();
    handlers.abort_all();
    while handlers.join_next().await.is_some() {}
    state.jobs.lock().await.stop(None).await;
    if !api.is_finished() && timeout(Duration::from_secs(5), &mut api).await.is_err() {
        api.abort();
        let _ = api.await;
    }
    let _ = fs::remove_file(config.socket());
    drop(lock);
    result
}

async fn handle(
    stream: UnixStream,
    config: Config,
    state: Arc<State>,
    shutdown: CancellationToken,
) -> Result<()> {
    anyhow::ensure!(
        stream.peer_cred()?.uid() == unsafe { libc::geteuid() },
        "Control client belongs to another user"
    );
    let (read, mut write) = stream.into_split();
    let mut line = String::new();
    timeout(
        Duration::from_secs(5),
        BufReader::new(read).take(1024).read_line(&mut line),
    )
    .await??;
    let request = serde_json::from_str::<Request>(&line).or_else(|error| {
        // Pre-selection clients sent just the LFM3 action.
        serde_json::from_str::<ModelAction>(&line)
            .map(|action| Request::Model {
                model: ModelName::lfm3(),
                action,
            })
            .map_err(|_| error)
    });
    let ttl = match &request {
        Ok(
            Request::Start { ttl }
            | Request::Model {
                action: ModelAction::Load { ttl },
                ..
            },
        ) => *ttl,
        _ => None,
    };
    let _activity = if request.is_ok() {
        Some(state.lifetime.begin(ttl).context("Cook is shutting down")?)
    } else {
        None
    };
    let exiting = matches!(request, Ok(Request::Shutdown));
    let result = match request {
        Ok(Request::Ping | Request::Start { .. }) => {
            Ok(format!("Cook is running at {}", config.endpoint()))
        }
        Ok(Request::Model {
            model,
            action: ModelAction::StopModel,
        }) => {
            let active = state.jobs.lock().await.stop(Some(&model)).await;
            Ok(if active {
                format!("Stopped {model}")
            } else {
                format!("{model} is already stopped")
            })
        }
        Ok(Request::Model { model, action }) => {
            work(config, &state, model, !matches!(action, ModelAction::Pull)).await
        }
        Ok(Request::Remove { model }) => remove(&state, &model).await,
        Ok(Request::Shutdown) => {
            state.jobs.lock().await.stop(None).await;
            Ok("Stopped Cook".into())
        }
        Err(error) => Err(error).context("Invalid control request"),
    };
    let response = match result {
        Ok(message) => Response { ok: true, message },
        Err(error) => Response {
            ok: false,
            message: format!("{error:#}"),
        },
    };
    let mut bytes = serde_json::to_vec(&response)?;
    bytes.push(b'\n');
    let result = write.write_all(&bytes).await;
    if exiting {
        shutdown.cancel();
    }
    result?;
    Ok(())
}

async fn work(config: Config, state: &State, model: ModelName, run: bool) -> Result<String> {
    let mut phase = {
        let mut jobs = state.jobs.lock().await;
        let Jobs {
            running,
            pulling,
            backend,
        } = &mut *jobs;
        let slot = if run { running } else { pulling };
        if slot.as_ref().is_some_and(|job| job.task.is_finished())
            && let Some(previous) = slot.take()
        {
            let _ = previous.task.await;
        }
        if let Some(job) = slot.as_ref() {
            anyhow::ensure!(
                job.model == model,
                "Cook is already {} {}. Use `cook down {}` before {} {model}",
                if run { "serving" } else { "pulling" },
                job.model,
                job.model,
                if run { "loading" } else { "pulling" },
            );
            job.phase.clone()
        } else {
            let recipe = Recipe::load(&config.home, &model)?;
            let source = recipe.model.id.clone();
            let revision = recipe.model.revision.clone();
            let cancel = CancellationToken::new();
            let (sender, receiver) = watch::channel(Phase::Starting);
            let worker_cancel = cancel.clone();
            let worker_config = config.clone();
            let backend = backend.clone();
            let history = state.history.clone();
            let task = tokio::spawn(async move {
                let result = if run {
                    model::run(
                        worker_config,
                        &recipe,
                        worker_cancel,
                        &sender,
                        &backend,
                        &history,
                    )
                    .await
                } else {
                    pull(&worker_config, &recipe, &worker_cancel, &history).await
                };
                match result {
                    Ok(()) if !run => {
                        sender.send_replace(Phase::Ready);
                    }
                    Ok(()) => {
                        sender
                            .send_replace(Phase::Finished(format!("{} was stopped", recipe.name)));
                    }
                    Err(error) => {
                        sender.send_replace(Phase::Finished(format!("{error:#}")));
                    }
                }
            });
            *slot = Some(Instance {
                model: model.clone(),
                source,
                revision,
                cancel,
                task,
                phase: receiver.clone(),
            });
            receiver
        }
    };
    loop {
        let current = phase.borrow().clone();
        match current {
            Phase::Ready => {
                if run {
                    state.history.used(model.as_str())?;
                }
                return Ok(if run {
                    format!("{model} is ready at {}/v1", config.endpoint())
                } else {
                    format!("Pulled {model}; model files are cached locally")
                });
            }
            Phase::Finished(error) => {
                anyhow::bail!("{error}; see {}", config.log(&model).display())
            }
            Phase::Starting => {}
        }
        phase.changed().await.context("Model worker exited")?;
    }
}

async fn pull(
    config: &Config,
    recipe: &Recipe,
    cancel: &CancellationToken,
    history: &History,
) -> Result<()> {
    let log = config.log(&recipe.name);
    tokio::select! {
        _ = cancel.cancelled() => anyhow::bail!("Model download cancelled"),
        result = timeout(Duration::from_secs(recipe.server.startup_timeout_secs), artifacts::acquire(recipe, &config.home, &log)) => {
            let snapshot = result.context("Model download timed out")??;
            history.pulled(recipe, &snapshot)?;
            Ok(())
        },
    }
}

async fn remove(state: &State, model: &ModelName) -> Result<String> {
    // Prevent another up or pull from starting between shutdown and deletion.
    let mut jobs = state.jobs.lock().await;
    let pending = jobs
        .active()
        .find(|job| &job.model == model)
        .map(|job| (job.source.clone(), job.revision.clone()));
    jobs.stop(Some(model)).await;
    state.history.remove(
        model,
        pending,
        jobs.active()
            .map(|job| (job.source.as_str(), job.revision.as_str())),
    )
}

impl Jobs {
    fn active(&self) -> impl Iterator<Item = &Instance> {
        self.pulling
            .iter()
            .chain(&self.running)
            .filter(|job| !job.task.is_finished())
    }

    async fn stop(&mut self, model: Option<&ModelName>) -> bool {
        // Cancel both operations before waiting, including a run waiting for a pull's lock.
        let matches = |job: &Instance| model.is_none_or(|name| name == &job.model);
        if self.running.as_ref().is_some_and(matches) {
            self.backend.send_replace(None);
        }
        let jobs = [
            self.pulling.take_if(|job| matches(job)),
            self.running.take_if(|job| matches(job)),
        ];
        let active = jobs.iter().flatten().any(|job| !job.task.is_finished());
        for job in jobs.iter().flatten() {
            job.cancel.cancel();
        }
        for job in jobs.into_iter().flatten() {
            let _ = job.task.await;
        }
        active
    }
}
