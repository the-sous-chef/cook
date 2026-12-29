//! Install reviewed releases and their private dependencies without a system-wide installer.
use std::{
    fs,
    path::{Path, PathBuf},
    time::Duration,
};

use anyhow::{Context, Result, ensure};
use serde::Deserialize;
use sha2::{Digest, Sha256};
use tokio::{
    io::AsyncWriteExt,
    time::{Instant, timeout_at},
};
use tokio_util::sync::CancellationToken;

use crate::{requirements::Target, runtime::install_command, security};

#[derive(Debug, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub(crate) struct Release {
    pub version: String,
    url: String,
    sha256: String,
    pub libgomp: Option<Libgomp>,
}

#[derive(Debug, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub(crate) struct Libgomp {
    url: String,
    sha256: String,
}

impl Release {
    pub fn reviewed(
        engine: &str,
        definition: &str,
        parent: Option<String>,
        request: &toml::Table,
    ) -> Result<(Self, Target)> {
        let bundled: toml::Value = toml::from_str(definition)?;
        if let Some(local) = parent {
            ensure!(
                toml::from_str::<toml::Value>(&local)? == bundled,
                "{engine} engine sources and security settings are protected"
            );
        }
        let releases = &bundled["tool"]["cook"]["release"];
        let release = if releases.get("version").is_some() {
            releases
        } else {
            releases
                .get(std::env::consts::ARCH)
                .with_context(|| format!("No {engine} release for {}", std::env::consts::ARCH))?
        };
        let release: Self = release.clone().try_into()?;
        crate::runtime::check_version(engine, request, &release.version)?;
        Ok((release, Target::read(&bundled)?))
    }

    pub fn cache_key(&self) -> String {
        let mut key = format!("archive-{}", &self.sha256[..16]);
        if let Some(package) = &self.libgomp {
            key.push('-');
            key.push_str(&package.sha256[..16]);
        }
        key
    }

    pub async fn prepare(
        &self,
        home: &Path,
        log: &Path,
        cancel: &CancellationToken,
        deadline: Instant,
    ) -> Result<PathBuf> {
        let runtimes = home.join("runtimes");
        security::private_dir(&runtimes)?;
        let directory = runtimes.join(self.cache_key());
        if !directory.try_exists()? {
            let staging = tempfile::Builder::new()
                .prefix(".install-")
                .tempdir_in(&runtimes)?;
            security::private_dir(staging.path())?;
            let archive = staging.path().join("release.tar.gz");
            download(&self.url, &self.sha256, &archive, cancel, deadline).await?;
            // Only unpack authenticated bytes. Publish the entire release at once.
            let unpacked = staging.path().join("package");
            security::private_dir(&unpacked)?;
            let mut command = security::command("/usr/bin/tar");
            // GNU tar running as root would restore the publisher's UID. Cook
            // only runs binaries owned by its own user, including in containers.
            #[cfg(target_os = "linux")]
            command.args(["--no-same-owner", "--no-same-permissions"]);
            command
                .arg("-xzf")
                .arg(&archive)
                .args(["--strip-components", "1", "-C"])
                .arg(&unpacked)
                .env_remove("HF_TOKEN")
                .env_remove("HUGGING_FACE_HUB_TOKEN");
            install_command(command, "Cannot extract runtime", log, cancel, deadline).await?;
            fs::rename(&unpacked, &directory).context("Cannot install runtime")?;
        }
        security::private_dir(&directory)?;
        Ok(directory)
    }
}

impl Libgomp {
    const NAME: &str = "libgomp.so.1";

    fn missing(trace: &[u8]) -> bool {
        String::from_utf8_lossy(trace)
            .lines()
            .any(|line| line.trim() == "libgomp.so.1 => not found")
    }

    pub async fn prepare(
        &self,
        directory: &Path,
        executable: &Path,
        log: &Path,
        cancel: &CancellationToken,
        deadline: Instant,
    ) -> Result<()> {
        let library = directory.join(Self::NAME);
        if security::open_readonly(&library)?.is_some() {
            return Ok(());
        }
        security::open_readonly(executable)?.context("Missing runtime executable")?;
        // Ask the same loader that will start the engine. This includes indirect
        // dependencies and doesn't guess where the distro stores its libraries.
        let mut probe = security::command(executable);
        probe
            .env("LD_TRACE_LOADED_OBJECTS", "1")
            .env("LC_ALL", "C")
            .arg("--version")
            .kill_on_drop(true);
        let output = tokio::select! {
            _ = cancel.cancelled() => anyhow::bail!("Startup cancelled"),
            result = timeout_at(deadline, probe.output()) =>
                result.context("Library check timed out")??,
        };
        if !Self::missing(&output.stdout) {
            return Ok(());
        }

        let extractor = Path::new("/usr/bin/dpkg-deb");
        ensure!(
            extractor.is_file(),
            "Missing libgomp.so.1. Install libgomp with your system package manager or provide dpkg-deb for Cook's private copy"
        );
        crate::logs::append(log, b"cook: Installing a private copy of libgomp.so.1\n")?;
        let staging = tempfile::tempdir_in(directory)?;
        let archive = staging.path().join("libgomp1.deb");
        download(&self.url, &self.sha256, &archive, cancel, deadline)
            .await
            .context("Cannot download libgomp.so.1. You can also install libgomp1 on the host")?;
        let unpacked = staging.path().join("package");
        let mut command = security::command(extractor);
        command.arg("--extract").arg(&archive).arg(&unpacked);
        install_command(command, "Cannot extract libgomp1", log, cancel, deadline).await?;
        // The pinned builds search $ORIGIN. Publish only the regular library
        // beside the executable, without a symlink or a loader environment override.
        let source = unpacked.join(format!(
            "usr/lib/{}-linux-gnu/libgomp.so.1.0.0",
            std::env::consts::ARCH
        ));
        security::open_readonly(&source)?
            .context("Missing libgomp.so.1 in the reviewed package")?;
        fs::rename(source, library).context("Cannot install libgomp.so.1")
    }
}

async fn download(
    url: &str,
    sha256: &str,
    path: &Path,
    cancel: &CancellationToken,
    deadline: Instant,
) -> Result<()> {
    let transfer = async {
        let response = reqwest::Client::builder()
            .https_only(true)
            .no_proxy()
            .redirect(reqwest::redirect::Policy::limited(5))
            .connect_timeout(Duration::from_secs(15))
            .read_timeout(Duration::from_secs(60))
            .build()?
            .get(url)
            .send()
            .await?
            .error_for_status()?;
        save(response, path, sha256).await
    };
    tokio::select! {
        _ = cancel.cancelled() => anyhow::bail!("Startup cancelled"),
        result = timeout_at(deadline, transfer) =>
            result.context("Runtime download timed out")?,
    }
}

async fn save(mut response: reqwest::Response, path: &Path, sha256: &str) -> Result<()> {
    let mut file = tokio::fs::File::from_std(security::private_file(path, false)?);
    let mut digest = Sha256::new();
    let mut size = 0;
    while let Some(bytes) = response.chunk().await? {
        size += bytes.len();
        ensure!(size <= 256 * 1024 * 1024, "Runtime archive is too large");
        digest.update(&bytes);
        file.write_all(&bytes).await?;
    }
    file.flush().await?;
    ensure!(
        format!("{:x}", digest.finalize()) == sha256,
        "Runtime archive checksum mismatch"
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_a_missing_libgomp_triggers_installation() {
        assert!(Libgomp::missing(
            b"\tlibc.so.6 => /lib/libc.so.6\n\tlibgomp.so.1 => not found\n"
        ));
        assert!(!Libgomp::missing(
            b"\tlibgomp.so.1 => /lib/libgomp.so.1 (0x1234)\n\tlibcuda.so.1 => not found\n"
        ));
        assert!(!Libgomp::missing(b"libgomp.so.10 => not found\n"));
        assert!(!Libgomp::missing(b""));
    }

    #[tokio::test]
    async fn private_libgomp_is_reused_but_symlinks_are_rejected() {
        let root = tempfile::tempdir().unwrap();
        let library = root.path().join(Libgomp::NAME);
        let package = Libgomp {
            url: String::new(),
            sha256: String::new(),
        };
        let executable = root.path().join("absent");
        let log = root.path().join("log");
        let cancel = CancellationToken::new();
        let prepare = || package.prepare(root.path(), &executable, &log, &cancel, Instant::now());
        security::write(&library, "cached").unwrap();
        prepare().await.unwrap();
        fs::rename(&library, &executable).unwrap();
        std::os::unix::fs::symlink(&executable, &library).unwrap();
        assert!(prepare().await.is_err());
        assert!(!log.exists());
    }

    #[tokio::test]
    async fn archive_must_match_the_reviewed_digest_before_extraction() {
        let root = tempfile::tempdir().unwrap();
        let sha256 = format!("{:x}", Sha256::digest(b"release"));
        let response =
            |body: &'static str| reqwest::Response::from(axum::http::Response::new(body));
        let good = root.path().join("good");
        save(response("release"), &good, &sha256).await.unwrap();
        assert_eq!(fs::read(good).unwrap(), b"release");
        let bad = root.path().join("bad");
        assert!(save(response("altered"), &bad, &sha256).await.is_err());
    }
}
