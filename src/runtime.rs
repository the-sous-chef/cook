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

pub(crate) async fn install_command(
    command: Command,
    context: &'static str,
    log: &Path,
    cancel: &CancellationToken,
    deadline: Instant,
) -> Result<()> {
    let output = security::private_file(log, true)?;
    let mut process = Process::spawn(command, &output).context(context)?;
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
