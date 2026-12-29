//! Runtime setup is independent of model downloads and serving options.
use std::{
    fs,
    io::Write,
    path::{Path, PathBuf},
    time::Duration,
};

use anyhow::{Context, Result, ensure};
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

/// The selector never enters an install command or cache key. The paired
/// engine cookbook supplies the concrete release for this platform.
pub(crate) fn check_version(engine: &str, request: &toml::Table, reviewed: &str) -> Result<()> {
    ensure!(
        !reviewed.is_empty() && reviewed != "latest",
        "Missing exact {engine} release"
    );
    if request.is_empty() {
        return Ok(());
    }
    let key = engine.replace('.', "-");
    let requested = request
        .get(&key)
        .and_then(toml::Value::as_str)
        .filter(|_| request.len() == 1)
        .with_context(|| format!("Expected only {key} in [runtime]"))?;
    ensure!(
        requested == "latest" || requested == reviewed,
        "Unsupported {engine} version. Expected latest or {reviewed}"
    );
    Ok(())
}

#[derive(Debug, PartialEq, Eq)]
pub(crate) enum Project<'a> {
    Uv(&'a uv::Project),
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
    pub fn cache_key(&self) -> String {
        match self {
            Self::Uv(project) => project.cache_key().to_owned(),
            Self::LockedArchive(release) | Self::Archive { release, .. } => release.cache_key(),
        }
    }

    pub async fn prepare(
        self,
        home: &Path,
        log: &Path,
        cancel: &CancellationToken,
        deadline: Instant,
    ) -> Result<Environment> {
        let environment = match self {
            Self::Uv(project) => project.prepare(home, log, cancel, deadline).await,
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
                let executable = directory.join(executable);
                if cfg!(target_os = "linux")
                    && let Some(package) = &release.libgomp
                {
                    package
                        .prepare(&directory, &executable, log, cancel, deadline)
                        .await?;
                }
                Ok(Environment {
                    executable,
                    directory,
                })
            }
        }?;
        mark_managed(&environment.directory, &self.cache_key())?;
        Ok(environment)
    }
}

const MARKER: &str = ".cook-runtime";

// Only an environment prepared by Cook may be removed automatically.
// Never follow a runtime directory or marker symlink into another cache.
fn mark_managed(directory: &Path, key: &str) -> Result<()> {
    let path = directory.join(MARKER);
    if let Some(saved) = security::read(&path)? {
        ensure!(saved == key, "Unexpected runtime cache identity");
        return Ok(());
    }
    let mut marker = tempfile::NamedTempFile::new_in(directory)?;
    marker.write_all(key.as_bytes())?;
    marker.persist(&path)?;
    Ok(())
}

fn valid_key(key: &str) -> bool {
    let digest = |s: &str| s.len() == 16 && s.bytes().all(|b| b.is_ascii_hexdigit());
    let Some((prefix, hash)) = key.rsplit_once('-') else {
        return false;
    };
    digest(hash)
        && (crate::engines::SUPPORTED.contains(&prefix)
            || prefix == "archive"
            || prefix.strip_prefix("archive-").is_some_and(digest))
}

// Detach while the controller still holds the resource lock. Deleting
// thousands of package files can then proceed without blocking new users.
pub(crate) fn stage_removal(home: &Path, key: &str) -> Result<Option<PathBuf>> {
    ensure!(valid_key(key), "Invalid runtime key");
    let root = home.join("runtimes");
    let directory = root.join(key);
    if security::open_dir(&root)?.is_none() || security::open_dir(&directory)?.is_none() {
        return Ok(None);
    }
    ensure!(
        security::read(&directory.join(MARKER))?.as_deref() == Some(key),
        "Unrecognized runtime directory {}",
        directory.display()
    );
    let temporary = root.join(format!(".removing-{}", security::random_key()?));
    fs::rename(directory, &temporary).context("Cannot move runtime for removal")?;
    Ok(Some(temporary))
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

#[cfg(test)]
mod tests {
    use super::*;
    use std::os::unix::fs::symlink;

    #[test]
    fn only_detach_a_matching_managed_runtime() -> Result<()> {
        let home = tempfile::tempdir()?;
        let root = home.path().join("runtimes");
        let key = "archive-1234567890abcdef-0123456789abcdef";
        let directory = root.join(key);
        security::private_dir(&directory)?;
        assert!(stage_removal(home.path(), "../runtimes").is_err());
        assert!(stage_removal(home.path(), key).is_err());
        let marker = directory.join(MARKER);
        fs::write(&marker, "another-key")?;
        assert!(stage_removal(home.path(), key).is_err());
        fs::remove_file(&marker)?;
        let external = home.path().join("other");
        security::private_dir(&external)?;
        mark_managed(&external, key)?;
        symlink(external.join(MARKER), &marker)?;
        assert!(stage_removal(home.path(), key).is_err());
        fs::remove_file(&marker)?;
        fs::remove_dir(&directory)?;
        symlink(&external, &directory)?;
        assert!(stage_removal(home.path(), key).is_err());
        fs::remove_file(&directory)?;
        security::private_dir(&directory)?;
        mark_managed(&directory, key)?;
        symlink(&external, directory.join("python"))?;
        let staged = stage_removal(home.path(), key)?.unwrap();
        assert!(!directory.exists());
        fs::remove_dir_all(staged)?;
        assert!(external.join(MARKER).is_file());
        Ok(())
    }
}
