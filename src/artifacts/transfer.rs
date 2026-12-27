//! Resume pinned weights across network failures, cancellation and restarts.
use std::{fs, os::unix::fs::MetadataExt, path::Path, time::Duration};

use anyhow::{Context, Result, bail, ensure};
use reqwest::{Response, StatusCode, header};
use sha2::{Digest, Sha256};
use tokio::{
    io::{AsyncReadExt, AsyncWriteExt},
    time::{Instant, sleep},
};

use super::{Fetch, Partial, Phase, Transfer, basename, record, security};

const MAX_WEIGHT: u64 = 1 << 40;
const MAX_METADATA: u64 = 128 << 20;
const RETRIES: u32 = 3;

struct Weight {
    size: u64,
    sha256: String,
}

impl Weight {
    fn from_hub(response: &Response, revision: &str) -> Result<Self> {
        // Only the original Hub response identifies the LFS object. A storage
        // provider's ETag can identify an entirely different representation.
        let value = |key| response.headers().get(key).and_then(|v| v.to_str().ok());
        ensure!(
            value("x-repo-commit").is_some_and(|id| id.eq_ignore_ascii_case(revision)),
            "Missing or mismatched Hub revision"
        );
        let size = value("x-linked-size")
            .and_then(|n| n.parse::<u64>().ok())
            .filter(|n| (1..=MAX_WEIGHT).contains(n))
            .context("Missing or invalid Hub weight size")?;
        let digest = value("x-linked-etag").context("Missing Hub weight SHA-256")?;
        let digest = digest
            .strip_prefix('"')
            .and_then(|s| s.strip_suffix('"'))
            .unwrap_or(digest);
        ensure!(
            digest.len() == 64 && digest.bytes().all(|b| b.is_ascii_hexdigit()),
            "Invalid Hub weight SHA-256"
        );
        Ok(Self {
            size,
            sha256: digest.to_ascii_lowercase(),
        })
    }

    async fn verify(
        &self,
        path: &Path,
        phase: &tokio::sync::watch::Sender<Phase>,
        transfer: &mut Transfer,
    ) -> Result<()> {
        // Read back the entire staged file, including bytes from prior processes.
        let file = security::open_readonly(path)?.context("Missing partial weight")?;
        ensure!(
            file.metadata()?.len() == self.size,
            "Invalid staged weight size"
        );
        let mut file = tokio::fs::File::from_std(file);
        transfer.verifying = true;
        transfer.bytes = 0;
        transfer.resumed = 0;
        transfer.elapsed = Duration::ZERO;
        phase.send_replace(Phase::Downloading(Some(transfer.clone())));
        let mut progress = Instant::now();
        let mut hash = Sha256::new();
        let mut buf = vec![0; 1024 * 1024];
        loop {
            let n = file.read(&mut buf).await?;
            if n == 0 {
                break;
            }
            hash.update(&buf[..n]);
            transfer.bytes += n as u64;
            if progress.elapsed() >= Duration::from_millis(250) {
                phase.send_replace(Phase::Downloading(Some(transfer.clone())));
                progress = Instant::now();
            }
        }
        if format!("{:x}", hash.finalize()) != self.sha256 {
            fs::remove_file(path)?;
            bail!("Weight SHA-256 mismatch. Discarded the partial file");
        }
        Ok(())
    }
}

impl Fetch<'_> {
    pub(super) async fn download(
        &self,
        name: &str,
        required: bool,
        transfer: &mut Transfer,
    ) -> Result<Option<u64>> {
        let url = format!(
            "{}/{}/resolve/{}/{name}",
            self.origin, self.source.id, self.source.revision
        );
        let mut retries = 0;
        loop {
            let error = match self.attempt(name, &url, required, transfer).await {
                Ok(size) => return Ok(size),
                Err(error) => error,
            };
            if retries == RETRIES || !transient(&error) {
                return Err(error);
            }
            let seconds = 1 << retries;
            retries += 1;
            record(
                self.log,
                &format!("Retrying {name} in {seconds}s ({retries}/{RETRIES})"),
            )?;
            sleep(Duration::from_secs(seconds)).await;
        }
    }

    async fn attempt(
        &self,
        name: &str,
        url: &str,
        required: bool,
        transfer: &mut Transfer,
    ) -> Result<Option<u64>> {
        let weight = if self.source.is_halogen() {
            let (size, sha256) = crate::engines::halogen::digest(name)?;
            Some(Weight {
                size,
                sha256: sha256.to_owned(),
            })
        } else if self.selected_files.is_some() || name.ends_with(".safetensors") {
            let response = self
                .request(self.hub.head(url))
                .await?
                .error_for_status()
                .map_err(reqwest::Error::without_url)?;
            Some(Weight::from_hub(&response, &self.source.revision)?)
        } else {
            None
        };
        // The snapshot lock covers all attempts. Only weights with a trusted
        // digest may outlive this attempt. Metadata starts fresh every time.
        let partial = match &weight {
            Some(weight) => Partial::weight(self.snapshot, name, &weight.sha256),
            None => Partial::new(self.snapshot)?,
        };
        let file = security::private_file(&partial.path, true)?;
        let info = file.metadata()?;
        ensure!(
            info.nlink() == 1,
            "Unexpected hard link to partial download"
        );
        let mut offset = info.len();
        let expected = weight.as_ref().map(|w| w.size);
        if offset > expected.unwrap_or(0) {
            file.set_len(0)?;
            offset = 0;
        }
        transfer.total = expected;
        transfer.bytes = offset;
        transfer.resumed = offset;
        transfer.elapsed = Duration::ZERO;
        if offset > 0 {
            record(self.log, &format!("Resuming {name} at byte {offset}"))?;
            self.phase
                .send_replace(Phase::Downloading(Some(transfer.clone())));
        }

        if expected != Some(offset) {
            if let Some(total) = expected {
                super::check_space(self.snapshot, total - offset)?;
            }
            let Some((response, start)) = self.get_bytes(url, offset, expected, required).await?
            else {
                return Ok(None);
            };
            if start == 0 && info.len() > 0 {
                record(
                    self.log,
                    &format!("Server returned the full file. Restarting {name}"),
                )?;
                file.set_len(0)?;
            }
            transfer.bytes = start;
            transfer.resumed = start;
            transfer.total = expected.or_else(|| response.content_length());
            let limit = if weight.is_some() {
                MAX_WEIGHT
            } else {
                MAX_METADATA
            };
            let mut output = tokio::fs::File::from_std(file);
            let result = self
                .receive(name, transfer, response, &mut output, limit)
                .await;
            // Finish pending writes even when the response stream broke.
            output.flush().await?;
            result?;
            output.sync_all().await?;
        }
        if let Some(weight) = weight {
            record(self.log, &format!("Verifying SHA-256 for {name}"))?;
            weight.verify(&partial.path, self.phase, transfer).await?;
        }
        fs::rename(&partial.path, self.snapshot.join(basename(name)))?;
        Ok(Some(transfer.bytes))
    }

    async fn get_bytes(
        &self,
        url: &str,
        mut offset: u64,
        expected: Option<u64>,
        required: bool,
    ) -> Result<Option<(Response, u64)>> {
        let get = || {
            self.client
                .get(url)
                .header(header::ACCEPT_ENCODING, "identity")
        };
        let mut response = if offset > 0 {
            self.request(get().header(header::RANGE, format!("bytes={offset}-")))
                .await?
        } else {
            self.request(get()).await?
        };
        if offset > 0 && response.status() == StatusCode::RANGE_NOT_SATISFIABLE {
            // Keep the prefix until a complete response has passed header checks.
            response = self.request(get()).await?;
            offset = 0;
        }
        if response.status() == StatusCode::NOT_FOUND && !required {
            return Ok(None);
        }
        let response = response
            .error_for_status()
            .map_err(reqwest::Error::without_url)?;
        let start = response_start(&response, offset, expected)?;
        Ok(Some((response, start)))
    }

    async fn receive(
        &self,
        name: &str,
        transfer: &mut Transfer,
        mut response: Response,
        output: &mut tokio::fs::File,
        limit: u64,
    ) -> Result<()> {
        let start = Instant::now();
        let mut progress = start;
        let mut last_log = start;
        while let Some(chunk) = response
            .chunk()
            .await
            .map_err(reqwest::Error::without_url)?
        {
            transfer.bytes += chunk.len() as u64;
            ensure!(
                transfer.bytes <= transfer.total.unwrap_or(limit).min(limit),
                "Model artifact is too large: {name}"
            );
            output.write_all(&chunk).await?;
            if progress.elapsed() >= Duration::from_millis(250) {
                transfer.elapsed = start.elapsed();
                self.phase
                    .send_replace(Phase::Downloading(Some(transfer.clone())));
                progress = Instant::now();
            }
            if last_log.elapsed() >= Duration::from_secs(5) {
                record(
                    self.log,
                    &format!("Downloading {name}: {} MiB", transfer.bytes / (1024 * 1024)),
                )?;
                last_log = Instant::now();
            }
        }
        if transfer.bytes == 0 || transfer.total.is_some_and(|n| n != transfer.bytes) {
            return Err(std::io::Error::new(
                std::io::ErrorKind::UnexpectedEof,
                "Incomplete model artifact",
            )
            .into());
        }
        Ok(())
    }
}

fn response_start(response: &Response, offset: u64, total: Option<u64>) -> Result<u64> {
    let range = response.headers().get(header::CONTENT_RANGE);
    match response.status() {
        StatusCode::OK => {
            ensure!(
                range.is_none(),
                "Unexpected Content-Range for a full response"
            );
            if let (Some(size), Some(len)) = (total, response.content_length()) {
                ensure!(size == len, "Incorrect weight Content-Length");
            }
            Ok(0)
        }
        StatusCode::PARTIAL_CONTENT if offset > 0 => {
            let size = total.context("Range without a known size")?;
            let expected = format!("bytes {offset}-{}/{size}", size - 1);
            ensure!(
                range.is_some_and(|v| v == expected.as_str())
                    && response.content_length().is_none_or(|n| n == size - offset),
                "Invalid Content-Range for resumed weight"
            );
            Ok(offset)
        }
        status => bail!("Unexpected HTTP status {status} for download"),
    }
}

fn transient(error: &anyhow::Error) -> bool {
    if let Some(err) = error.downcast_ref::<reqwest::Error>() {
        return match err.status() {
            Some(code) => {
                code.is_server_error()
                    || matches!(
                        code,
                        StatusCode::REQUEST_TIMEOUT | StatusCode::TOO_MANY_REQUESTS
                    )
            }
            None => err.is_timeout() || err.is_request() || err.is_body() || err.is_decode(),
        };
    }
    error
        .downcast_ref::<std::io::Error>()
        .is_some_and(|err| err.kind() == std::io::ErrorKind::UnexpectedEof)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn requires_the_hub_digest_size_and_pinned_revision() {
        let revision = "d".repeat(40);
        let response = |hash: &str, size: &str| {
            Response::from(
                axum::http::Response::builder()
                    .header("x-repo-commit", &revision)
                    .header("x-linked-size", size)
                    .header("x-linked-etag", hash)
                    .header("etag", "a".repeat(64))
                    .body("")
                    .unwrap(),
            )
        };
        let hash = "1".repeat(64);
        assert!(Weight::from_hub(&response(&hash, "1"), &revision).is_ok());
        assert!(Weight::from_hub(&response(&hash, "1"), &"f".repeat(40)).is_err());
        for bad in ["", &"f".repeat(40), &"z".repeat(64)] {
            assert!(Weight::from_hub(&response(bad, "1"), &revision).is_err());
        }
        for bad in ["0", "bad", "1099511627777"] {
            assert!(Weight::from_hub(&response(&hash, bad), &revision).is_err());
        }
    }
}
