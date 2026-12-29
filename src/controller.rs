use std::{
    fs,
    io::ErrorKind,
    os::unix::fs::PermissionsExt,
    sync::{Arc, Weak},
    time::Duration,
};

use anyhow::{Context, Result};
use fs2::FileExt;
use tokio::{
    io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader},
    net::{TcpListener, UnixListener, UnixStream},
    signal::unix::{SignalKind, signal},
    sync::{Mutex, watch},
    task::{JoinHandle, JoinSet},
    time::{Instant, sleep, sleep_until, timeout},
};
use tokio_util::sync::{CancellationToken, DropGuard};

use crate::{
    Config, ModelAction, ModelName, Request, Response,
    engines::Stage,
    gateway::{Gateway, Servers},
    history::History,
    lifetime::{Lifetime, Ttl},
    logs::{self, Event},
    model,
    process::ProcessExit,
    progress::Transfer,
    recipe::{Recipe, RecipeInput, Source},
    security,
};

#[derive(Clone)]
pub(crate) enum Phase {
    Preparing(&'static str),
    Downloading(Option<Transfer>),
    Engine(Stage),
    Ready { cached: bool },
    Finished(String),
}

struct Instance {
    // Each running model owns a socket slot. Pulls have no socket.
    slot: Option<usize>,
    model: ModelName,
    version: String,
    started: Instant,
    sources: Arc<[Source]>,
    cancel: CancellationToken,
    task: JoinHandle<()>,
    phase: watch::Receiver<Phase>,
    // Only connected pull clients hold strong references. A running engine
    // has its own lifetime and does not use this guard.
    pullers: Weak<DropGuard>,
}

#[derive(Default)]
struct Jobs {
    instances: Vec<Instance>,
}

pub(crate) struct State {
    jobs: Mutex<Jobs>,
    pub servers: Arc<Servers>,
    pub history: History,
    pub lifetime: Lifetime,
}

impl State {
    pub async fn starting(&self) -> Vec<ModelName> {
        self.jobs
            .lock()
            .await
            .active()
            .filter(|job| {
                job.slot.is_some()
                    && !job.cancel.is_cancelled()
                    && !matches!(
                        *job.phase.borrow(),
                        Phase::Ready { .. } | Phase::Finished(_)
                    )
            })
            .map(|job| job.model.clone())
            .collect()
    }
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
        logs::server(format_args!("Cook is already running"));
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
        .map_err(|error| {
            if error.kind() == std::io::ErrorKind::AddrInUse {
                std::io::Error::new(
                    error.kind(),
                    format!(
                        "port {} is in use. Set COOK_PORT to use a different port",
                        config.port
                    ),
                )
                .into()
            } else {
                anyhow::Error::new(error).context(format!("cannot listen on {}", config.endpoint()))
            }
        })?;
    let history = History::load(&config.home)?;
    history.refresh(&config.home)?;
    let lifetime = Lifetime::new(ttl);
    let state = Arc::new(State {
        jobs: Mutex::new(Jobs::default()),
        servers: Arc::new(Servers::default()),
        history,
        lifetime: lifetime.clone(),
    });
    let shutdown = CancellationToken::new();
    let api_shutdown = shutdown.clone();
    let router = Gateway::new(config.home.clone(), state.clone()).router();
    let listener = UnixListener::bind(config.socket())?;
    fs::set_permissions(config.socket(), fs::Permissions::from_mode(0o600))?;
    logs::server(format_args!("Listening on {}", config.endpoint()));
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
                logs::server(format_args!("Cook idle timeout reached; shutting down"));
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
                        if let Err(error) = handle(stream, config.clone(), state, shutdown).await {
                            // A client can disconnect while a progress or final reply is in flight.
                            if error.downcast_ref::<std::io::Error>().is_some_and(|e| {
                                matches!(e.kind(), ErrorKind::BrokenPipe | ErrorKind::ConnectionReset | ErrorKind::ConnectionAborted)
                            }) {
                                return;
                            }
                            Event::error("controller", "control_request_failed").cause(&error).record(&config.home);
                            logs::server(format_args!("Control request: {error:#}"));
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
    let peer = match stream.peer_cred() {
        Ok(peer) => peer,
        // `cook models` can close its socket probe before macOS returns peer credentials.
        Err(error) if error.kind() == ErrorKind::NotConnected => return Ok(()),
        Err(error) => return Err(error.into()),
    };
    anyhow::ensure!(
        peer.uid() == unsafe { libc::geteuid() },
        "Control client belongs to another user"
    );
    let (read, mut write) = stream.into_split();
    let mut read = BufReader::new(read);
    let mut line = String::new();
    timeout(
        Duration::from_secs(5),
        (&mut read)
            .take(crate::MAX_CONTROL_BYTES as u64)
            .read_line(&mut line),
    )
    .await??;
    if line.is_empty() {
        return Ok(());
    }
    anyhow::ensure!(
        line.ends_with('\n'),
        "Incomplete or oversized control request"
    );
    let request = serde_json::from_str::<Request>(&line).or_else(|error| {
        // Pre-selection clients sent just the LFM3 action.
        serde_json::from_str::<ModelAction>(&line)
            .map(|action| Request::Model {
                model: ModelName::lfm3(),
                action,
                recipe_version: None,
                bundle: None,
                update: None,
                progress: false,
                hf_token: None,
            })
            .map_err(|_| error)
    });
    drop(line);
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
        Ok(Request::Ping | Request::Start { .. }) => Ok(config.endpoint()),
        Ok(Request::Model {
            model,
            action: ModelAction::StopModel,
            ..
        }) => {
            let mut jobs = state.jobs.lock().await;
            if jobs.stop(Some(&model)).await {
                Ok(String::new())
            } else if let Some(hint) = model.suggestion(jobs.active().map(|job| job.model.as_str()))
                && !state.history.contains(&model)
            {
                Err(anyhow::anyhow!("model \"{model}\" is not running. {hint}"))
            } else {
                Ok(format!("{model} is already stopped"))
            }
        }
        Ok(Request::Model {
            model,
            action,
            recipe_version,
            bundle,
            update,
            progress,
            hf_token,
        }) => {
            let run = !matches!(action, ModelAction::Pull);
            let prepare = async {
                if matches!(bundle, Some(RecipeInput::File { .. })) {
                    anyhow::ensure!(
                        run && recipe_version.is_some(),
                        "A local cookbook requires a versioned load request"
                    );
                }
                let registry = matches!(bundle, Some(RecipeInput::Registry(_)));
                anyhow::ensure!(
                    update.is_none() || (!run && registry && recipe_version.is_some()),
                    "Only a versioned registry pull can update an installation"
                );
                let recipe = match &bundle {
                    Some(input) => input.resolve(&model)?,
                    None => Recipe::load(&config.home, &model)?,
                };
                if let Some(expected) = &recipe_version {
                    anyhow::ensure!(
                        &recipe.version == expected,
                        "Recipe version mismatch for {model}. Requested {expected}, controller found {}",
                        recipe.version
                    );
                }
                let message = work(
                    config.clone(),
                    &state,
                    recipe,
                    run,
                    registry,
                    hf_token,
                    progress.then_some(&mut write),
                )
                .await?;
                if let (Some(source), Some(RecipeInput::Registry(pair))) = (update, bundle) {
                    // Serialize the switch against removal and new workers.
                    let jobs = state.jobs.lock().await;
                    let current = pair.resolve(&model)?;
                    anyhow::ensure!(
                        state.history.installed(&current),
                        "The installed recipe changed during the pull. Retry 'cook pull {model}'"
                    );
                    let previous = pair.install_update(&config.home, source, &model)?;
                    drop(jobs);
                    if let Some(previous) = previous {
                        state.history.retire(&previous);
                    }
                }
                Ok(message)
            };
            // Each socket carries one request. Watch for EOF independently of
            // progress writes, including quiet pulls and stalled downloads.
            tokio::select! {
                biased;
                _ = read.fill_buf(), if !run => return Ok(()),
                result = prepare => result,
            }
        }
        Ok(Request::Remove { model }) => remove(&state, &model).await,
        Ok(Request::Shutdown) => {
            state.jobs.lock().await.stop(None).await;
            Ok(String::new())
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

async fn work(
    config: Config,
    state: &State,
    recipe: Recipe,
    run: bool,
    registry: bool,
    hf_token: Option<String>,
    mut display: Option<&mut tokio::net::unix::OwnedWriteHalf>,
) -> Result<String> {
    let model = recipe.name.clone();
    let (mut phase, started, reused, _puller) = {
        let mut jobs = state.jobs.lock().await;
        jobs.instances.retain(|job| !job.task.is_finished());
        // Share a load by name, and keep a single independent pull.
        let existing = jobs.instances.iter().position(|job| {
            if run {
                job.slot.is_some() && job.model == model
            } else {
                job.slot.is_none()
            }
        });
        let mut puller = None;
        let mut reusable = existing;
        if let Some(index) = existing {
            let job = &mut jobs.instances[index];
            // The last pull client may have disconnected, or a prior load
            // may be finishing eviction. Don't attach to a stopping worker.
            puller = job.pullers.upgrade();
            if job.cancel.is_cancelled() || (!run && puller.is_none()) {
                let _ = (&mut job.task).await;
                jobs.instances.remove(index);
                reusable = None;
            }
        }
        // A pull can update the installed recipe alongside a ready worker.
        // Switch only on a later load of that installation, never during a stream.
        let serving = run
            && reusable.is_some_and(|i| {
                let worker = &jobs.instances[i];
                worker.version == recipe.version
                    && matches!(*worker.phase.borrow(), Phase::Ready { .. })
            });
        if run
            && registry
            && let Some(index) = reusable
            && jobs.instances[index].version != recipe.version
            && state.history.installed(&recipe)
            && matches!(*jobs.instances[index].phase.borrow(), Phase::Ready { .. })
        {
            anyhow::ensure!(
                state.servers.evict_idle(Some(&model)).await.is_some(),
                "{model} is busy. Retry after the current request finishes to use the pulled update"
            );
            let _ = (&mut jobs.instances[index].task).await;
            jobs.instances.remove(index);
            reusable = None;
        }
        anyhow::ensure!(
            jobs.active().all(|job| job.model != model
                || job.version == recipe.version
                || (serving && job.slot.is_none())
                || (!run
                    && registry
                    && job.slot.is_some()
                    && matches!(*job.phase.borrow(), Phase::Ready { .. }))),
            "A different recipe version of {model} is active. Run 'cook down {model}' first"
        );
        if let Some(index) = reusable {
            let job = &jobs.instances[index];
            anyhow::ensure!(
                job.model == model,
                "already pulling \"{}\". Run 'cook down {}' first",
                job.model,
                job.model
            );
            let ready = matches!(*job.phase.borrow(), Phase::Ready { .. });
            if run && ready {
                anyhow::ensure!(state.servers.touch(&model), "{model} was stopped");
            }
            (job.phase.clone(), job.started, ready, puller)
        } else {
            let sources: Arc<[Source]> = std::iter::once(&recipe.model.source)
                .chain(&recipe.draft)
                .cloned()
                .collect();
            let cancel = CancellationToken::new();
            let puller = (!run).then(|| Arc::new(cancel.clone().drop_guard()));
            let (sender, receiver) = watch::channel(if run {
                Phase::Preparing(recipe.engine.name())
            } else {
                Phase::Downloading(None)
            });
            let worker_cancel = cancel.clone();
            let worker_config = config.clone();
            let servers = state.servers.clone();
            let slot = run.then(|| jobs.next_slot());
            let history = state.history.clone();
            let usage = history.track(sources.clone(), recipe.engine.project().cache_key());
            let started = Instant::now();
            let version = recipe.version.clone();
            let task = tokio::spawn(async move {
                let _usage = usage;
                let job = model::Job {
                    config: &worker_config,
                    recipe: &recipe,
                    cancel: &worker_cancel,
                    phase: &sender,
                    history: &history,
                    hf_token,
                };
                let result = if let Some(slot) = slot {
                    model::run(job, &servers, slot).await
                } else {
                    model::pull(job).await
                };
                let outcome = match result {
                    Ok(()) if !run => return,
                    Ok(()) => format!("{} was stopped", recipe.name),
                    Err(_) if worker_cancel.is_cancelled() => {
                        format!("{} was stopped", recipe.name)
                    }
                    Err(error) => {
                        worker_failure(&worker_config, &recipe, run, &sender.borrow(), error)
                    }
                };
                sender.send_replace(Phase::Finished(outcome));
            });
            jobs.instances.push(Instance {
                slot,
                model: model.clone(),
                version,
                started,
                sources,
                cancel,
                task,
                phase: receiver.clone(),
                pullers: puller.as_ref().map(Arc::downgrade).unwrap_or_default(),
            });
            (receiver, started, false, puller)
        }
    };
    let mut refresh = false;
    loop {
        let current = phase.borrow_and_update().clone();
        let transferring = matches!(&current, Phase::Downloading(Some(file))
            if file.position.is_some() || file.bytes > 0);
        let timed = run && !matches!(current, Phase::Downloading(Some(_)));
        let mut progress = match current {
            Phase::Ready { cached } => {
                if run {
                    state.history.used(model.as_str())?;
                    let state = if reused { "already running" } else { "ready" };
                    return Ok(format!("{model} is {state} at {}/v1", config.endpoint()));
                }
                return Ok(if cached {
                    format!("{model} is already downloaded")
                } else {
                    String::new()
                });
            }
            Phase::Finished(error) => anyhow::bail!("{error}"),
            Phase::Preparing(engine) => format!("Preparing {engine}..."),
            Phase::Engine(Stage::Starting(engine)) => format!("Starting {engine}..."),
            Phase::Engine(Stage::Loading) => format!("Loading {model}..."),
            Phase::Engine(Stage::Cache) => "Preparing KV cache...".to_owned(),
            Phase::Engine(Stage::Warmup) => format!("Warming up {model}..."),
            Phase::Engine(Stage::Readiness) => "Checking readiness...".to_owned(),
            Phase::Downloading(None) => format!("Checking {model}..."),
            Phase::Downloading(Some(transfer)) => transfer.message(&model),
        };
        if let Some(write) = display.as_mut() {
            // Suppress short-lived steps, notably cache checks.
            if !transferring && !refresh {
                tokio::select! {
                    result = phase.changed() => {
                        result.context("Model worker exited")?;
                        continue;
                    }
                    _ = sleep(Duration::from_millis(150)) => {}
                }
            }
            let seconds = started.elapsed().as_secs();
            if timed && seconds > 0 {
                progress.push_str(&format!("  {seconds}s"));
            }
            let mut line = serde_json::to_vec(&serde_json::json!({"progress": progress}))?;
            line.push(b'\n');
            write.write_all(&line).await?;
            // Align refreshes to the shared worker's clock, even for late joiners.
            if timed {
                tokio::select! {
                    biased;
                    result = phase.changed() => {
                        result.context("Model worker exited")?;
                        refresh = false;
                    }
                    _ = sleep_until(started + Duration::from_secs(seconds + 1)) => refresh = true,
                }
                continue;
            }
        }
        phase.changed().await.context("Model worker exited")?;
    }
}

// Record the failure in the worker exactly once, even if several clients are
// waiting on the same job or the engine exits after all clients have returned.
fn worker_failure(
    config: &Config,
    recipe: &Recipe,
    run: bool,
    phase: &Phase,
    error: anyhow::Error,
) -> String {
    let name = &recipe.name;
    let exit = error.downcast_ref::<ProcessExit>();
    let code = match phase {
        _ if matches!(exit, Some(ProcessExit::Engine(_))) => "engine_exited",
        Phase::Preparing(_) => "runtime_setup_failed",
        Phase::Downloading(_) => "download_failed",
        _ => "engine_failed",
    };
    let mut event = Event::error(if run { "up" } else { "pull" }, code)
        .for_model(name, recipe.engine.name())
        .cause(&error);
    if let Some(ProcessExit::Engine(status) | ProcessExit::Setup(status)) = exit {
        event.exit_code = status.code();
    }
    let path = event.record(&config.home).or_else(|| {
        let log = config.log(name);
        log.is_file().then_some(log)
    });
    let verb = if run { "load" } else { "download" };
    let mut message = format!("failed to {verb} \"{name}\". {error:#}");
    if let Some(path) = path {
        let path = std::env::var_os("HOME")
            .and_then(|home| {
                path.strip_prefix(home)
                    .ok()
                    .map(|suffix| std::path::Path::new("~").join(suffix))
            })
            .unwrap_or(path);
        message.push_str(&format!("\nSee {}", path.display()));
    }
    message
}

async fn remove(state: &State, model: &ModelName) -> Result<String> {
    // Prevent another up or pull from starting between shutdown and deletion.
    let mut jobs = state.jobs.lock().await;
    let pending = jobs
        .active()
        .find(|job| &job.model == model)
        .map(|job| job.sources.to_vec());
    jobs.stop(Some(model)).await;
    state.history.remove(
        model,
        pending,
        jobs.active().flat_map(|job| job.sources.iter()),
    )
}

impl Jobs {
    fn active(&self) -> impl Iterator<Item = &Instance> {
        self.instances.iter().filter(|job| !job.task.is_finished())
    }

    fn next_slot(&self) -> usize {
        (0..)
            .find(|&slot| self.instances.iter().all(|job| job.slot != Some(slot)))
            .unwrap()
    }

    async fn stop(&mut self, model: Option<&ModelName>) -> bool {
        let matches = |job: &Instance| model.is_none_or(|name| name == &job.model);
        let active = self.active().any(matches);
        // Signal every matching job first, including loads waiting for a
        // download or a startup slot. Other engines keep serving.
        for job in self.instances.iter().filter(|job| matches(job)) {
            job.cancel.cancel();
        }
        for job in self.instances.iter_mut().filter(|job| matches(job)) {
            if !job.task.is_finished() {
                let _ = (&mut job.task).await;
            }
        }
        self.instances.retain(|job| !matches(job));
        active
    }
}
