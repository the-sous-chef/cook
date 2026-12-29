mod artifacts;
mod controller;
mod engines;
mod gateway;
mod gguf;
mod history;
mod inference;
mod lifetime;
mod logs;
mod model;
mod models;
mod native;
mod preflight;
mod process;
mod progress;
mod recipe;
mod registry;
mod requirements;
mod runtime;
mod security;
mod uv;

use std::{env, path::PathBuf, process::Stdio, time::Duration};

use anyhow::{Context, Result, bail};
use clap::{Parser, Subcommand};
use serde::{Deserialize, Serialize};
use tokio::{
    io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader},
    net::UnixStream,
    time::{Instant, sleep, timeout},
};

use lifetime::Ttl;
use recipe::{ModelName, RecipeInput, Selection, UpTarget};

#[derive(Parser)]
#[command(color = clap::ColorChoice::Never, version, about = "Run models from cookbooks. Use them anywhere")]
struct Cli {
    #[command(subcommand)]
    command: Action,
}

#[derive(Subcommand)]
enum Action {
    /// Run the installed cookbook or download it on first use
    #[command(aliases = ["load", "serve", "run"])]
    Up {
        /// Model name, name@version, or path to a local model cookbook
        #[arg(value_name = "MODEL_OR_PATH")]
        model: UpTarget,
        #[command(flatten)]
        registry: registry::Registry,
        /// Prompt text or - to read stdin. Omit to load without generating
        prompt: Option<String>,
        /// Enable or disable thinking for this request (default: model preference)
        #[arg(long, requires = "prompt")]
        thinking: Option<bool>,
        /// Suppress the low RAM warning
        #[arg(short, long)]
        quiet: bool,
        /// Idle timeout (default: 5m); seconds, or s/m/h suffix; 0 disables it
        #[arg(long)]
        ttl: Option<Ttl>,
    },
    /// Stop serving a model and cancel any pulls for it
    Down { model: ModelName },
    /// Download a model or update its cookbook and weights
    Pull {
        /// Model name, optionally followed by @version
        model: Selection,
        #[command(flatten)]
        registry: registry::Registry,
    },
    /// Stop a model and remove its log and unshared model files
    #[command(visible_alias = "rm")]
    Remove { model: ModelName },
    /// List local models, live status and uptime
    Models {
        /// Output the raw Cook model catalog as JSON
        #[arg(long)]
        json: bool,
    },
    /// Show Cook server logs or the logs for one model
    Logs {
        /// Local model name. Omit to read the server log
        model: Option<ModelName>,
        /// Keep printing new output until Ctrl+C
        #[arg(short, long)]
        follow: bool,
        /// Show structured errors as JSON Lines
        #[arg(long)]
        json: bool,
    },
    /// Find cookbooks to download
    Search {
        /// Cookbook name or keyword
        query: Option<String>,
    },
    /// Start the Cook server
    Start {
        /// Keep the server in this terminal
        #[arg(long)]
        foreground: bool,
        /// Idle timeout (default: 5m); seconds, or s/m/h suffix; 0 disables it
        #[arg(long)]
        ttl: Option<Ttl>,
    },
    /// Stop the Cook server
    Stop,
}

#[derive(Clone)]
pub(crate) struct Config {
    home: PathBuf,
    port: u16,
}

impl Config {
    fn from_env() -> Result<Self> {
        let home = match env::var_os("COOK_HOME") {
            Some(path) => PathBuf::from(path),
            None => PathBuf::from(env::var_os("HOME").context("HOME is not set")?)
                .join("Library/Application Support/Cook"),
        };
        let home = std::path::absolute(home)?;
        let port = env::var("COOK_PORT")
            .unwrap_or_else(|_| "3500".into())
            .parse::<u16>()
            .context("COOK_PORT must be a port number")?;
        if port == 0 {
            bail!("COOK_PORT must be between 1 and 65535");
        }
        let config = Self { home, port };
        if config.socket().as_os_str().len() >= 104 {
            bail!("Cook's socket path is too long; set COOK_HOME to a shorter directory");
        }
        Ok(config)
    }

    fn socket(&self) -> PathBuf {
        self.home.join("control.sock")
    }

    fn log(&self, model: &ModelName) -> PathBuf {
        logs::output_path(&self.home, Some(model))
    }

    fn engine_socket(&self, slot: usize) -> PathBuf {
        // Keep the socket short even for long recipe names on macOS.
        self.home.join(format!("e{slot}.sock"))
    }

    fn endpoint(&self) -> String {
        format!("http://127.0.0.1:{}", self.port)
    }

    fn create_home(&self) -> Result<()> {
        security::private_dir(&self.home)
            .with_context(|| format!("Cannot create {}", self.home.display()))
    }
}

// Allow room for a Hub token in the private, newline-delimited control frame.
const MAX_CONTROL_BYTES: usize = 32 * 1024;

#[derive(Serialize, Deserialize)]
#[serde(rename_all = "lowercase", deny_unknown_fields)]
pub(crate) enum Request {
    Ping,
    Start {
        ttl: Option<Ttl>,
    },
    Model {
        model: ModelName,
        action: ModelAction,
        #[serde(skip_serializing_if = "Option::is_none")]
        recipe_version: Option<String>,
        #[serde(skip_serializing_if = "Option::is_none")]
        bundle: Option<RecipeInput>,
        #[serde(skip_serializing_if = "Option::is_none")]
        update: Option<String>,
        #[serde(default)]
        progress: bool,
        #[serde(skip_serializing_if = "Option::is_none")]
        hf_token: Option<String>,
    },
    Remove {
        model: ModelName,
    },
    Shutdown,
}

// Older controllers exchanged the action alone and served only LFM3.
#[derive(Clone, Copy, Serialize, Deserialize)]
#[serde(rename_all = "lowercase", deny_unknown_fields)]
pub(crate) enum ModelAction {
    Pull,
    #[serde(rename = "run")]
    LegacyLoad,
    Load {
        ttl: Option<Ttl>,
    },
    StopModel,
}

#[derive(Serialize, Deserialize)]
pub(crate) struct Response {
    ok: bool,
    message: String,
}

#[derive(Deserialize)]
#[serde(untagged)]
enum Frame {
    Progress { progress: String },
    Done(Response),
}

fn notice(message: &str) {
    if !message.is_empty() {
        eprintln!("{message}");
    }
}

#[tokio::main]
async fn main() {
    if let Err(error) = run().await {
        let kind = error
            .downcast_ref::<std::io::Error>()
            .map(std::io::Error::kind);
        let mut message = format!("{error:#}");
        // Keep acronyms and variable names like COOK_HOME intact.
        if message
            .as_bytes()
            .get(1)
            .is_some_and(u8::is_ascii_lowercase)
            && let Some(first) = message.get_mut(..1)
        {
            first.make_ascii_lowercase();
        }
        logs::server(format_args!("{message}"));
        std::process::exit(if kind == Some(std::io::ErrorKind::InvalidInput) {
            2
        } else {
            1
        });
    }
}

async fn run() -> Result<()> {
    let cli = Cli::parse();
    let config = Config::from_env()?;
    if !matches!(cli.command, Action::Logs { .. }) {
        config.create_home()?;
    }
    match cli.command {
        Action::Logs {
            model,
            follow,
            json,
        } => logs::show(&config.home, model.as_ref(), follow, json).await,
        Action::Start {
            foreground: true,
            ttl,
        } => {
            if env::var_os("_COOK_BACKGROUND").is_some() {
                logs::background(&config.home);
            }
            controller::serve(config.clone(), ttl.unwrap_or_default())
                .await
                .inspect_err(|e| {
                    let code = match e.downcast_ref::<std::io::Error>() {
                        Some(e) if e.kind() == std::io::ErrorKind::AddrInUse => "port_in_use",
                        _ => "controller_failed",
                    };
                    logs::Event::error("start", code)
                        .cause(e)
                        .record(&config.home);
                })
        }
        Action::Start {
            foreground: false,
            ttl,
        } => {
            let (stream, reused) = connect_or_launch(&config).await?;
            let request = match ttl {
                Some(_) => Request::Start { ttl },
                None => Request::Ping,
            };
            let endpoint = exchange(&config, stream, request).await?;
            if reused && ttl.is_none() {
                eprintln!("Cook is already running at {endpoint}");
            }
            Ok(())
        }
        Action::Remove { model } => models::remove(&config, model).await,
        Action::Models { json } => models::list(&config, json).await.inspect_err(|error| {
            logs::Event::error("models", "catalog_read_failed")
                .cause(error)
                .record(&config.home);
        }),
        Action::Pull { model, registry } => {
            let resolved = registry.resolve_pull(&config.home, &model).await?;
            // Dropping this request closes only our connection and clears
            // terminal progress. The controller owns the shared download.
            tokio::select! {
                result = prepare_model(&config, &resolved, ModelAction::Pull) => {
                    let message = result?;
                    if resolved.update.is_some() {
                        let recipe = &resolved.recipe;
                        eprintln!("Updated {} to {}@{}.", recipe.name, recipe.id, &recipe.version[7..19]);
                    } else {
                        notice(&message);
                    }
                },
                interrupted = tokio::signal::ctrl_c() => {
                    interrupted?;
                    std::process::exit(130);
                }
            }
            Ok(())
        }
        Action::Up {
            model,
            registry,
            prompt,
            thinking,
            quiet,
            ttl,
        } => {
            let prompt = prompt.map(inference::read_prompt).transpose()?;
            let resolved = registry.resolve_up(&config.home, &model, quiet).await?;
            let recipe = &resolved.recipe;
            if matches!(resolved.bundle, RecipeInput::File { .. }) {
                recipe.check_platform()?;
                if !quiet
                    && let Some(warning) = recipe
                        .requirements
                        .ram_warning(requirements::physical_memory())
                {
                    eprintln!("Warning for {}. {warning}", recipe.name);
                }
            }
            let ready = prepare_model(&config, &resolved, ModelAction::Load { ttl }).await?;
            if let Some(prompt) = prompt {
                inference::generate(&config, recipe, &prompt, thinking, ttl).await
            } else {
                println!("{ready}");
                Ok(())
            }
        }
        Action::Down { model } => stop(&config, Some(model)).await,
        Action::Search { .. } => bail!("cookbook search is not available yet"),
        Action::Stop => stop(&config, None).await,
    }
}

async fn connect_if_running(config: &Config) -> Result<Option<UnixStream>> {
    match UnixStream::connect(config.socket()).await {
        Ok(stream) => Ok(Some(stream)),
        Err(error)
            if matches!(
                error.kind(),
                std::io::ErrorKind::NotFound | std::io::ErrorKind::ConnectionRefused
            ) =>
        {
            Ok(None)
        }
        Err(error) => Err(error).context("Cannot connect to the Cook controller"),
    }
}

async fn stop(config: &Config, model: Option<ModelName>) -> Result<()> {
    let Some(stream) = connect_if_running(config).await? else {
        eprintln!(
            "{} is already stopped",
            model.as_ref().map_or("Cook", ModelName::as_str)
        );
        return Ok(());
    };
    let shutdown = model.is_none();
    let request = match model {
        Some(model) => Request::Model {
            model,
            action: ModelAction::StopModel,
            recipe_version: None,
            bundle: None,
            update: None,
            progress: false,
            hf_token: None,
        },
        None => Request::Shutdown,
    };
    let message = exchange(config, stream, request).await?;
    notice(&message);
    if shutdown {
        timeout(Duration::from_secs(15), async {
            while config.socket().exists() {
                sleep(Duration::from_millis(25)).await;
            }
        })
        .await
        .context("Cook is still shutting down; check controller.log")?;
    }
    Ok(())
}

async fn prepare_model(
    config: &Config,
    resolved: &registry::Resolved,
    action: ModelAction,
) -> Result<String> {
    let recipe = &resolved.recipe;
    let (stream, _) = connect_or_launch(config).await?;
    let message = exchange(
        config,
        stream,
        Request::Model {
            model: recipe.name.clone(),
            action,
            recipe_version: Some(recipe.version.clone()),
            bundle: Some(resolved.bundle.clone()),
            update: resolved.update.clone(),
            progress: progress::Line::enabled(),
            // The controller can outlive this shell, login, or account.
            hf_token: artifacts::auth::token(),
        },
    )
    .await?;
    resolved.installed()?;
    Ok(message)
}

async fn connect_or_launch(config: &Config) -> Result<(UnixStream, bool)> {
    if let Some(stream) = connect_if_running(config).await? {
        return Ok((stream, true));
    }
    let log_path = logs::output_path(&config.home, None);
    let cursor = logs::Cursor::end(&log_path)?;
    let mut command = security::command(env::current_exe()?);
    command
        .args(["start", "--foreground"])
        .current_dir(&config.home)
        .env("COOK_HOME", &config.home)
        .env("COOK_PORT", config.port.to_string())
        .env("_COOK_BACKGROUND", "1")
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null());
    // Keep Cook and its models running after the caller's terminal closes.
    unsafe {
        command.pre_exec(|| {
            if libc::setsid() == -1 {
                return Err(std::io::Error::last_os_error());
            }
            Ok(())
        });
    }
    let mut controller = command
        .spawn()
        .context("Cannot start the Cook controller")?;
    let deadline = Instant::now() + Duration::from_secs(10);
    loop {
        if let Ok(stream) = UnixStream::connect(config.socket()).await {
            // Reap a losing concurrent controller if it has already exited.
            let _ = controller.try_wait();
            return Ok((stream, false));
        }
        if let Some(status) = controller.try_wait()?
            && !status.success()
        {
            // Report startup errors from this launch only. Older log entries
            // may describe an unrelated failure.
            if let Ok(bytes) = cursor.tail(&log_path, 4096)
                && let Ok(text) = std::str::from_utf8(&bytes)
                && let Some(reason) = text.lines().find(|line| !line.trim().is_empty())
            {
                bail!("{reason}");
            }
            bail!(
                "Cook server exited with {status}; see {}",
                log_path.display()
            );
        }
        if Instant::now() >= deadline {
            bail!("Controller did not start; see {}", log_path.display());
        }
        sleep(Duration::from_millis(50)).await;
    }
}

async fn send_request(mut stream: UnixStream, request: &impl Serialize) -> Result<Response> {
    anyhow::ensure!(
        stream.peer_cred()?.uid() == unsafe { libc::geteuid() },
        "Controller belongs to another user"
    );
    let mut bytes = serde_json::to_vec(request)?;
    bytes.push(b'\n');
    anyhow::ensure!(
        bytes.len() <= MAX_CONTROL_BYTES,
        "Cook request exceeds {MAX_CONTROL_BYTES} bytes. Check the size of your cookbook and Hugging Face token."
    );
    stream.write_all(&bytes).await?;
    drop(bytes);
    let mut reader = BufReader::new(stream);
    let mut display = progress::Line::default();
    timeout(runtime::MAX_STARTUP + Duration::from_secs(100), async {
        loop {
            let mut line = String::new();
            (&mut reader).take(64 * 1024).read_line(&mut line).await?;
            match serde_json::from_str(&line)
                .context("controller disconnected. Check controller.log")?
            {
                Frame::Progress { progress } => display.show(&progress),
                Frame::Done(response) => return Ok(response),
            }
        }
    })
    .await
    .context("timed out waiting for Cook. Check the log or use 'cook down <model>' to cancel")?
}

async fn exchange(config: &Config, stream: UnixStream, request: Request) -> Result<String> {
    let mut response = send_request(stream, &request).await?;
    // Retry only an explicit protocol rejection. Never send an unnamed request
    // for a different model, even if the old server already has LFM3 loaded.
    if !response.ok
        && response
            .message
            .starts_with("Invalid control request: unknown variant `model`")
        && let Request::Model {
            model,
            action,
            recipe_version: None,
            bundle: None,
            ..
        } = &request
    {
        if model.as_str() != ModelName::LFM3 {
            bail!("The running Cook server only supports LFM3. Run `cook stop`, then retry");
        }
        let legacy = match action {
            ModelAction::Load { ttl: None } => ModelAction::LegacyLoad,
            other => *other,
        };
        response = send_request(UnixStream::connect(config.socket()).await?, &legacy).await?;
    }
    if !response.ok {
        if matches!(
            request,
            Request::Model {
                bundle: Some(RecipeInput::File { .. }),
                ..
            }
        ) && response.message.starts_with("Invalid control request")
        {
            bail!(
                "The running Cook server rejected the cookbook path. Run 'cook stop' and retry to start the updated server"
            );
        }
        if matches!(
            request,
            Request::Start { .. }
                | Request::Model {
                    action: ModelAction::Load { ttl: Some(_) },
                    ..
                }
        ) && response
            .message
            .starts_with("Invalid control request: unknown variant ")
        {
            bail!(
                "The running Cook server does not support --ttl. Run `cook stop`, then retry to start the updated server"
            );
        }
        bail!("{}", response.message);
    }
    Ok(response.message)
}
