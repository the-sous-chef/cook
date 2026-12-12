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
    Config, Request, Response, artifacts,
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
    cancel: CancellationToken,
    task: JoinHandle<()>,
    phase: watch::Receiver<Phase>,
}

struct State {
    running: Mutex<Option<Instance>>,
    pulling: Mutex<Option<Instance>>,
    backend: watch::Sender<Option<Backend>>,
    history: History,
    lifetime: Lifetime,
}

pub(crate) async fn serve(config: Config, ttl: Ttl) -> Result<()> {
    config.create_home()?;
    let lock = security::private_file(&config.home.join("controller.lock"), false)?;
    if let Err(error) = lock.try_lock_exclusive() {
        if error.kind() == std::io::ErrorKind::WouldBlock {
            return Ok(());
        }
        return Err(error).context("Cannot lock controller state");
    }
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
    let key = security::api_key(&config.home)?;
    let history = History::load(&config.home)?;
    history.refresh(&config.home)?;
    let (backend, receiver) = watch::channel(None);
    let lifetime = Lifetime::new(ttl);
    let state = Arc::new(State {
        running: Mutex::new(None),
        pulling: Mutex::new(None),
        backend,
        history: history.clone(),
        lifetime: lifetime.clone(),
    });
    let shutdown = CancellationToken::new();
    let api_shutdown = shutdown.clone();
    let router = Gateway::new(&key, receiver, history, lifetime.clone()).router();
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
            result = &mut api => break Err(anyhow::anyhow!("Cook API server exited: {result:?}")),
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
    stop(&state).await;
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
    let request = serde_json::from_str::<Request>(&line);
    let ttl = match &request {
        Ok(Request::Start { ttl } | Request::Load { ttl }) => *ttl,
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
        Ok(Request::Pull) => work(config, &state, false).await,
        Ok(Request::Run | Request::Load { .. }) => work(config, &state, true).await,
        Ok(Request::StopModel) => {
            let active = stop(&state).await;
            Ok(if active {
                "Stopped lfm3".into()
            } else {
                "lfm3 is already stopped".into()
            })
        }
        Ok(Request::Shutdown) => {
            stop(&state).await;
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

async fn work(config: Config, state: &State, run: bool) -> Result<String> {
    let slot = if run { &state.running } else { &state.pulling };
    let mut phase = {
        let mut slot = slot.lock().await;
        if slot.as_ref().is_some_and(|job| job.task.is_finished())
            && let Some(previous) = slot.take()
        {
            let _ = previous.task.await;
        }
        if slot.is_none() {
            let cancel = CancellationToken::new();
            let (sender, receiver) = watch::channel(Phase::Starting);
            let worker_cancel = cancel.clone();
            let worker_config = config.clone();
            let backend = state.backend.clone();
            let history = state.history.clone();
            let task = tokio::spawn(async move {
                let result = if run {
                    model::run(worker_config, worker_cancel, &sender, &backend, &history).await
                } else {
                    pull(&worker_config, &worker_cancel, &history).await
                };
                match result {
                    Ok(()) if !run => {
                        sender.send_replace(Phase::Ready);
                    }
                    Ok(()) => {
                        sender.send_replace(Phase::Finished("lfm3 was stopped".into()));
                    }
                    Err(error) => {
                        sender.send_replace(Phase::Finished(format!("{error:#}")));
                    }
                }
            });
            *slot = Some(Instance {
                cancel,
                task,
                phase: receiver,
            });
        }
        slot.as_ref().unwrap().phase.clone()
    };
    loop {
        let current = phase.borrow().clone();
        match current {
            Phase::Ready => {
                if run {
                    state.history.used("lfm3")?;
                }
                return Ok(if run {
                    format!("lfm3 is ready at {}/v1", config.endpoint())
                } else {
                    "Pulled lfm3; model files are cached locally".into()
                });
            }
            Phase::Finished(error) => anyhow::bail!("{error}; see {}", config.log().display()),
            Phase::Starting => {}
        }
        phase.changed().await.context("Model worker exited")?;
    }
}

async fn pull(config: &Config, cancel: &CancellationToken, history: &History) -> Result<()> {
    let recipe = Recipe::load(&config.home)?;
    let log = config.log();
    tokio::select! {
        _ = cancel.cancelled() => anyhow::bail!("Model download cancelled"),
        result = timeout(Duration::from_secs(recipe.server.startup_timeout_secs), artifacts::acquire(&recipe, &config.home, &log)) => {
            let snapshot = result.context("Model download timed out")??;
            history.pulled("lfm3", &recipe, &snapshot)?;
            Ok(())
        },
    }
}

async fn stop(state: &State) -> bool {
    state.backend.send_replace(None);
    // Cancel both operations before waiting, including a run waiting for a pull's lock.
    let mut pulling = state.pulling.lock().await;
    let mut running = state.running.lock().await;
    for job in [pulling.as_ref(), running.as_ref()].into_iter().flatten() {
        job.cancel.cancel();
    }
    let active = pulling.is_some() || running.is_some();
    for slot in [&mut *pulling, &mut *running] {
        if let Some(job) = slot.take() {
            let _ = job.task.await;
        }
    }
    active
}
