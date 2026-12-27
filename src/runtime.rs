//! Runtime setup is independent of model downloads and serving options.
use std::{
    path::{Path, PathBuf},
    time::Duration,
};

use anyhow::{Context, Result};
use tokio::{
    process::Command,
    time::{Instant, timeout_at},
};
use tokio_util::sync::CancellationToken;

use crate::{
    native,
    process::{Process, ProcessExit},
    security, uv,
};

// Large multi-shard models can take hours on a residential connection.
pub(crate) const MAX_STARTUP: Duration = Duration::from_secs(4 * 60 * 60);

#[derive(Debug, PartialEq, Eq)]
pub(crate) enum Project<'a> {
    Uv(&'a uv::Project),
    Podman(&'a str),
    // An archive with a Python server and a publisher-supplied lockfile.
    LockedArchive(&'a native::Release),
    Archive {
        release: &'a native::Release,
        executable: &'static str,
    },
}

pub(crate) struct Environment {
    pub directory: PathBuf,
    pub executable: PathBuf,
}

impl Project<'_> {
    pub async fn prepare(
        self,
        home: &Path,
        log: &Path,
        cancel: &CancellationToken,
        deadline: Instant,
    ) -> Result<Environment> {
        match self {
            Self::Uv(project) => project.prepare(home, log, cancel, deadline).await,
            Self::Podman(image) => {
                anyhow::ensure!(
                    unsafe { libc::geteuid() } != 0,
                    "Use rootless Podman as a regular user"
                );
                let mut command = podman();
                command.args(["pull", "--policy=missing", image]);
                install_command(
                    command,
                    "Cannot fetch the pinned image with Podman",
                    log,
                    cancel,
                    deadline,
                )
                .await?;
                Ok(Environment {
                    executable: "podman".into(),
                    directory: home.to_owned(),
                })
            }
            Self::LockedArchive(release) => {
                let directory = release.prepare(home, log, cancel, deadline).await?;
                let mut command = security::command("uv");
                command
                    .args([
                        "sync",
                        "--no-config",
                        "--locked",
                        "--no-dev",
                        "--no-build",
                        "--managed-python",
                        "--python",
                        "3.12",
                    ])
                    .env("UV_PROJECT_ENVIRONMENT", directory.join(".venv"))
                    .current_dir(&directory);
                install_command(
                    command,
                    "Cannot prepare the locked Python server with uv",
                    log,
                    cancel,
                    deadline,
                )
                .await?;
                Ok(Environment {
                    executable: directory.join(".venv/bin/python"),
                    directory,
                })
            }
            Self::Archive {
                release,
                executable,
            } => {
                let directory = release.prepare(home, log, cancel, deadline).await?;
                Ok(Environment {
                    executable: directory.join(executable),
                    directory,
                })
            }
        }
    }
}

pub(crate) fn podman() -> Command {
    let mut command = security::command("podman");
    command.arg("--remote=false");
    if let Some(dir) = std::env::var_os("XDG_RUNTIME_DIR") {
        command.env("XDG_RUNTIME_DIR", dir);
    }
    command
}

pub(crate) async fn install_command(
    command: Command,
    context: &'static str,
    log: &Path,
    cancel: &CancellationToken,
    deadline: Instant,
) -> Result<()> {
    let mut process = Process::spawn(command, log).context(context)?;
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
