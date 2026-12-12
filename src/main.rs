mod artifacts;
mod controller;
mod gateway;
mod history;
mod inference;
mod lifetime;
mod model;
mod models;
mod preflight;
mod recipe;
mod security;

use std::{env, path::PathBuf, process::Stdio, time::Duration};

use anyhow::{Context, Result, bail};
use clap::{Parser, Subcommand, ValueEnum};
use serde::{Deserialize, Serialize};
use tokio::{
    io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader},
    net::UnixStream,
    time::{Instant, sleep, timeout},
};

use lifetime::Ttl;

#[derive(Parser)]
#[command(version, about = "Run a local inference server on Apple Silicon")]
struct Cli {
    #[command(subcommand)]
    command: Action,
}

#[derive(Subcommand)]
enum Action {
    /// Start the Cook server without downloading or loading a model
    Start {
        /// Keep the server in this terminal
        #[arg(long)]
        foreground: bool,
        /// Idle timeout (default: 5m); seconds, or s/m/h suffix; 0 disables it
        #[arg(long)]
        ttl: Option<Ttl>,
    },
    /// Download a model without preparing or starting its inference engine
    Pull { model: Model },
    /// Download, prepare, and load a model for API clients
    #[command(visible_alias = "serve")]
    Load {
        model: Model,
        /// Idle timeout (default: 5m); seconds, or s/m/h suffix; 0 disables it
        #[arg(long)]
        ttl: Option<Ttl>,
    },
    /// Generate one text response and exit (prompt argument or stdin)
    Run {
        model: Model,
        /// Prompt text; if omitted, read stdin to EOF without prompting
        prompt: Option<String>,
        /// Idle timeout (default: 5m); seconds, or s/m/h suffix; 0 disables it
        #[arg(long)]
        ttl: Option<Ttl>,
    },
    /// List models and basic info, most recently used first
    Models {
        /// Output the raw Cook model catalog as JSON
        #[arg(long)]
        json: bool,
    },
    /// Stop Cook, or unload one model while keeping Cook running
    Stop { model: Option<Model> },
}

#[derive(Clone, ValueEnum)]
enum Model {
    Lfm3,
}

impl Model {
    fn name(&self) -> &'static str {
        match self {
            Self::Lfm3 => "lfm3",
        }
    }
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

    fn log(&self) -> PathBuf {
        self.home.join("lfm3.log")
    }

    fn engine_socket(&self) -> PathBuf {
        self.home.join("engine.sock")
    }

    fn endpoint(&self) -> String {
        format!("http://127.0.0.1:{}", self.port)
    }

    fn create_home(&self) -> Result<()> {
        security::private_dir(&self.home)
            .with_context(|| format!("Cannot create {}", self.home.display()))
    }
}

#[derive(Serialize, Deserialize)]
#[serde(rename_all = "lowercase", deny_unknown_fields)]
pub(crate) enum Request {
    Ping,
    Start { ttl: Option<Ttl> },
    Pull,
    // Keep the existing private control protocol for load-only requests.
    Run,
    Load { ttl: Option<Ttl> },
    StopModel,
    Shutdown,
}

#[derive(Serialize, Deserialize)]
pub(crate) struct Response {
    ok: bool,
    message: String,
}

#[tokio::main]
async fn main() {
    if let Err(error) = run().await {
        eprintln!("cook: {error:#}");
        std::process::exit(1);
    }
}

async fn run() -> Result<()> {
    let cli = Cli::parse();
    let config = Config::from_env()?;
    config.create_home()?;
    match cli.command {
        Action::Start {
            foreground: true,
            ttl,
        } => controller::serve(config, ttl.unwrap_or_default()).await,
        Action::Start {
            foreground: false,
            ttl,
        } => {
            eprintln!("API key: {}", config.home.join("api-key").display());
            let stream = connect_or_launch(&config).await?;
            let request = match ttl {
                Some(_) => Request::Start { ttl },
                None => Request::Ping,
            };
            println!("{}", exchange(stream, request).await?);
            Ok(())
        }
        Action::Models { json } => models::list(&config, json).await,
        Action::Pull { .. } => {
            println!("{}", prepare_model(&config, true, None).await?);
            Ok(())
        }
        Action::Load { ttl, .. } => {
            println!("{}", prepare_model(&config, false, ttl).await?);
            Ok(())
        }
        Action::Run { model, prompt, ttl } => {
            let prompt = inference::read_prompt(prompt)?;
            eprintln!("{}", prepare_model(&config, false, ttl).await?);
            inference::run(&config, model.name(), &prompt, ttl).await
        }
        Action::Stop { model } => match UnixStream::connect(config.socket()).await {
            Ok(stream) => {
                let shutdown = model.is_none();
                let message = exchange(
                    stream,
                    if shutdown {
                        Request::Shutdown
                    } else {
                        Request::StopModel
                    },
                )
                .await?;
                println!("{message}");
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
            Err(error)
                if matches!(
                    error.kind(),
                    std::io::ErrorKind::NotFound | std::io::ErrorKind::ConnectionRefused
                ) =>
            {
                println!(
                    "{} is already stopped",
                    if model.is_some() { "lfm3" } else { "Cook" }
                );
                Ok(())
            }
            Err(error) => Err(error).context("Cannot connect to the Cook controller"),
        },
    }
}

async fn prepare_model(config: &Config, pull: bool, ttl: Option<Ttl>) -> Result<String> {
    let recipe = recipe::Recipe::load(&config.home)?;
    if !pull {
        recipe.check_platform()?;
    }
    eprintln!(
        "{} lfm3; missing files will be downloaded.",
        if pull { "Pulling" } else { "Loading" }
    );
    eprintln!("Logs: {}", config.log().display());
    eprintln!("API key: {}", config.home.join("api-key").display());
    let stream = connect_or_launch(config).await?;
    exchange(
        stream,
        if pull {
            Request::Pull
        } else if ttl.is_some() {
            Request::Load { ttl }
        } else {
            Request::Run
        },
    )
    .await
}

async fn connect_or_launch(config: &Config) -> Result<UnixStream> {
    match UnixStream::connect(config.socket()).await {
        Ok(stream) => return Ok(stream),
        Err(error)
            if matches!(
                error.kind(),
                std::io::ErrorKind::NotFound | std::io::ErrorKind::ConnectionRefused
            ) => {}
        Err(error) => return Err(error).context("Cannot connect to the Cook controller"),
    }
    let log = security::private_file(&config.home.join("controller.log"), true)?;
    let mut command = security::command(env::current_exe()?);
    command
        .args(["start", "--foreground"])
        .current_dir(&config.home)
        .env("COOK_HOME", &config.home)
        .env("COOK_PORT", config.port.to_string())
        .stdin(Stdio::null())
        .stdout(log.try_clone()?)
        .stderr(log);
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
            return Ok(stream);
        }
        if let Some(status) = controller.try_wait()?
            && !status.success()
        {
            bail!(
                "Cook server exited with {status}; see {}",
                config.home.join("controller.log").display()
            );
        }
        if Instant::now() >= deadline {
            bail!(
                "Controller did not start; see {}",
                config.home.join("controller.log").display()
            );
        }
        sleep(Duration::from_millis(50)).await;
    }
}

async fn exchange(mut stream: UnixStream, request: Request) -> Result<String> {
    anyhow::ensure!(
        stream.peer_cred()?.uid() == unsafe { libc::geteuid() },
        "Controller belongs to another user"
    );
    let mut bytes = serde_json::to_vec(&request)?;
    bytes.push(b'\n');
    stream.write_all(&bytes).await?;
    let mut line = String::new();
    timeout(
        Duration::from_secs(1900),
        BufReader::new(stream).take(64 * 1024).read_line(&mut line),
    )
    .await
    .context("Timed out waiting for Cook; check lfm3.log and use cook stop lfm3 to cancel")??;
    let response: Response =
        serde_json::from_str(&line).context("Controller disconnected; check controller.log")?;
    if !response.ok {
        if matches!(request, Request::Start { .. } | Request::Load { .. })
            && response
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
