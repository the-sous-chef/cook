//! Install a reviewed, self-contained release without a system-wide installer.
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
}

impl Release {
    pub fn reviewed(
        engine: &str,
        definition: &str,
        parent: Option<String>,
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
        Ok((release.clone().try_into()?, Target::read(&bundled)?))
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
        let directory = runtimes.join(format!("archive-{}", &self.sha256[..16]));
        if !directory.try_exists()? {
            let staging = tempfile::Builder::new()
                .prefix(".install-")
                .tempdir_in(&runtimes)?;
            security::private_dir(staging.path())?;
            let archive = staging.path().join("release.tar.gz");
            tokio::select! {
                _ = cancel.cancelled() => anyhow::bail!("Startup cancelled"),
                result = timeout_at(deadline, self.download(&archive)) =>
                    result.context("Runtime download timed out")??,
            }
            // Only unpack authenticated bytes. Publish the entire release at once.
            let unpacked = staging.path().join("package");
            security::private_dir(&unpacked)?;
            let mut command = security::command("/usr/bin/tar");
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

    async fn download(&self, path: &Path) -> Result<()> {
        let response = reqwest::Client::builder()
            .https_only(true)
            .no_proxy()
            .redirect(reqwest::redirect::Policy::limited(5))
            .connect_timeout(Duration::from_secs(15))
            .read_timeout(Duration::from_secs(60))
            .build()?
            .get(&self.url)
            .send()
            .await?
            .error_for_status()?;
        self.save(response, path).await
    }

    async fn save(&self, mut response: reqwest::Response, path: &Path) -> Result<()> {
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
            format!("{:x}", digest.finalize()) == self.sha256,
            "Runtime archive checksum mismatch"
        );
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn archive_must_match_the_reviewed_digest_before_extraction() {
        let root = tempfile::tempdir().unwrap();
        let release = Release {
            version: "test".into(),
            url: String::new(),
            sha256: format!("{:x}", Sha256::digest(b"release")),
        };
        let response =
            |body: &'static str| reqwest::Response::from(axum::http::Response::new(body));
        let good = root.path().join("good");
        release.save(response("release"), &good).await.unwrap();
        assert_eq!(fs::read(good).unwrap(), b"release");
        let bad = root.path().join("bad");
        assert!(release.save(response("altered"), &bad).await.is_err());
    }
}
