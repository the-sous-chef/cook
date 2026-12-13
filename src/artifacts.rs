//! Cook owns model acquisition; engines receive a complete local snapshot.

use std::{
    collections::BTreeSet,
    env, fs,
    io::Write,
    os::unix::fs::MetadataExt,
    path::{Path, PathBuf},
    time::Duration,
};

use anyhow::{Context, Result, ensure};
use fs2::FileExt;
use serde::{Deserialize, Serialize};
use tokio::{
    io::AsyncWriteExt,
    time::{Instant, sleep},
};

use crate::{
    preflight,
    recipe::{Model, Recipe},
    security,
};

const OPTIONAL: &[&str] = &[
    "tokenizer_config.json",
    "generation_config.json",
    "special_tokens_map.json",
    "added_tokens.json",
    "vocab.json",
    "merges.txt",
    "tokenizer.model",
    "chat_template.jinja",
    "model.safetensors.index.json",
];

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Manifest {
    model: String,
    revision: String,
    files: Vec<Artifact>,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Artifact {
    name: String,
    size: u64,
}

/// Move the recorded snapshot aside so a failed catalog write can restore it.
pub(crate) fn stage_removal(
    mut path: PathBuf,
    source: &str,
    revision: &str,
) -> Result<Option<(PathBuf, PathBuf)>> {
    // The catalog is persisted input. Validate it independently of today's recipe.
    Model::validate_source(source, revision)?;
    for component in ["models"]
        .into_iter()
        .chain(source.split('/'))
        .chain([revision])
    {
        path.push(component);
        let metadata = match fs::symlink_metadata(&path) {
            Ok(metadata) => metadata,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(None),
            Err(error) => return Err(error.into()),
        };
        ensure!(
            metadata.is_dir()
                && metadata.uid() == unsafe { libc::geteuid() }
                && metadata.mode() & 0o022 == 0,
            "Unsafe model cache directory: {}",
            path.display()
        );
    }
    let lock = security::private_file(&path.join("download.lock"), false)?;
    lock.try_lock_exclusive()
        .context("Model snapshot is in use")?;
    // A damaged or missing manifest should not prevent removal. Check the
    // directory itself and refuse to delete anything outside Cook's file set.
    for entry in fs::read_dir(&path)? {
        let entry = entry?;
        let name = entry.file_name();
        let name = name
            .to_str()
            .context("Unexpected filename in model snapshot")?;
        ensure!(
            entry.file_type()?.is_file()
                && (matches!(name, "complete.json" | "download.lock")
                    || (safe_name(name) && supported(name))
                    || Partial::is_name(name)),
            "Unexpected file in model snapshot: {}",
            entry.path().display()
        );
    }
    let staged = path.with_file_name(format!(".removing-{}", security::random_key()?));
    fs::rename(&path, &staged).context("Cannot move model snapshot for removal")?;
    Ok(Some((path, staged)))
}

pub(crate) async fn acquire(recipe: &Recipe, home: &Path, log: &Path) -> Result<PathBuf> {
    let client = reqwest::Client::builder()
        .https_only(true)
        .no_proxy()
        .redirect(reqwest::redirect::Policy::limited(5))
        .connect_timeout(Duration::from_secs(15))
        .read_timeout(Duration::from_secs(60))
        .build()?;
    acquire_with_client(recipe, home, log, &client, "https://huggingface.co").await
}

async fn acquire_with_client(
    recipe: &Recipe,
    home: &Path,
    log: &Path,
    client: &reqwest::Client,
    origin: &str,
) -> Result<PathBuf> {
    let mut snapshot = home.join("models");
    security::private_dir(&snapshot)?;
    for component in recipe.model.id.split('/') {
        snapshot.push(component);
        security::private_dir(&snapshot)?;
    }
    snapshot.push(&recipe.model.revision);
    security::private_dir(&snapshot)?;
    let lock = security::private_file(&snapshot.join("download.lock"), false)?;
    loop {
        match lock.try_lock_exclusive() {
            Ok(()) => break,
            Err(error) if error.kind() == std::io::ErrorKind::WouldBlock => {
                sleep(Duration::from_millis(50)).await
            }
            Err(error) => return Err(error.into()),
        }
    }
    let manifest_path = snapshot.join("complete.json");
    if let Some(text) = security::read(&manifest_path)? {
        let manifest: Manifest =
            serde_json::from_str(&text).context("Invalid cached model manifest")?;
        ensure!(
            manifest.model == recipe.model.id && manifest.revision == recipe.model.revision,
            "Cached model identity does not match the recipe"
        );
        let mut complete = true;
        for artifact in &manifest.files {
            ensure!(
                safe_name(&artifact.name) && supported(&artifact.name),
                "Unexpected cached model artifact"
            );
            match fs::metadata(snapshot.join(&artifact.name)) {
                Ok(metadata) if metadata.is_file() && metadata.len() == artifact.size => {}
                _ => {
                    complete = false;
                    let _ = fs::remove_file(snapshot.join(&artifact.name));
                }
            }
        }
        if complete {
            validate_complete(&snapshot, &manifest.files)?;
            record(log, "Using cached model snapshot")?;
            return Ok(snapshot);
        }
        fs::remove_file(&manifest_path)?;
    }
    record(
        log,
        &format!(
            "Preparing model {} at {}",
            recipe.model.id, recipe.model.revision
        ),
    )?;
    let source = preflight::hub_cache()?
        .join(format!("models--{}", recipe.model.id.replace('/', "--")))
        .join("snapshots")
        .join(&recipe.model.revision);
    let fetch = Fetch {
        recipe,
        client,
        origin,
        snapshot: &snapshot,
        source: &source,
        log,
    };
    let mut files = Vec::new();
    for name in ["config.json", "tokenizer.json"] {
        files.push(fetch.file(name, true).await?.unwrap());
    }
    for name in OPTIONAL {
        if let Some(file) = fetch.file(name, false).await? {
            files.push(file);
        }
    }
    // Reject code imports, model redirects, and escaping shard names before
    // using the index to decide which large weight files to download.
    preflight::model(&snapshot)?;
    let weights = weight_files(&snapshot)?;
    for name in weights {
        files.push(fetch.file(&name, true).await?.unwrap());
    }
    validate_complete(&snapshot, &files)?;
    let manifest = Manifest {
        model: recipe.model.id.clone(),
        revision: recipe.model.revision.clone(),
        files,
    };
    let temporary = Partial::new(&snapshot)?;
    security::write(&temporary.0, &serde_json::to_string_pretty(&manifest)?)?;
    fs::rename(&temporary.0, &manifest_path)?;
    record(log, "Model snapshot ready for local inference")?;
    Ok(snapshot)
}

struct Fetch<'a> {
    recipe: &'a Recipe,
    client: &'a reqwest::Client,
    origin: &'a str,
    snapshot: &'a Path,
    source: &'a Path,
    log: &'a Path,
}

impl Fetch<'_> {
    async fn file(&self, name: &str, required: bool) -> Result<Option<Artifact>> {
        ensure!(
            safe_name(name) && supported(name),
            "Unsupported model artifact: {name}"
        );
        let destination = self.snapshot.join(name);
        if destination.is_file() {
            let size = fs::metadata(&destination)?.len();
            ensure!(size > 0, "Cached model artifact is empty: {name}");
            return Ok(Some(Artifact {
                name: name.into(),
                size,
            }));
        }
        if let Ok(cached) = fs::canonicalize(self.source.join(name))
            && fs::metadata(&cached)?.is_file()
            && fs::metadata(&cached)?.len() > 0
        {
            let metadata = fs::metadata(&cached)?;
            ensure!(
                metadata.uid() == unsafe { libc::geteuid() } && metadata.mode() & 0o022 == 0,
                "Existing model cache artifact must be owned by you and not writable by others: {name}"
            );
            // Link the resolved regular blob, never the cache's symlink itself.
            // Do not chmod the link: it shares an inode with the existing cache.
            if fs::hard_link(&cached, &destination).is_ok() {
                record(self.log, &format!("Reused cached model artifact {name}"))?;
                return Ok(Some(Artifact {
                    name: name.into(),
                    size: fs::metadata(&destination)?.len(),
                }));
            }
        }
        record(self.log, &format!("Downloading model artifact {name}"))?;
        let mut request = self.client.get(format!(
            "{}/{}/resolve/{}/{name}",
            self.origin, self.recipe.model.id, self.recipe.model.revision
        ));
        if let Some(token) =
            env::var_os("HF_TOKEN").or_else(|| env::var_os("HUGGING_FACE_HUB_TOKEN"))
        {
            request = request.bearer_auth(token.to_string_lossy());
        }
        let mut response = request
            .send()
            .await
            .with_context(|| format!("Cannot download {name}"))?;
        if response.status() == reqwest::StatusCode::NOT_FOUND && !required {
            return Ok(None);
        }
        response
            .error_for_status_ref()
            .with_context(|| format!("Cannot download required model artifact {name}"))?;
        let expected = response.content_length();
        let partial = Partial::new(self.snapshot)?;
        let mut output = tokio::fs::File::from_std(security::private_file(&partial.0, false)?);
        let mut size = 0u64;
        let mut progress = Instant::now();
        while let Some(chunk) = response.chunk().await? {
            size += chunk.len() as u64;
            let limit = if name.ends_with(".safetensors") {
                1024 * 1024 * 1024 * 1024u64
            } else {
                128 * 1024 * 1024
            };
            ensure!(size <= limit, "Model artifact is too large: {name}");
            output.write_all(&chunk).await?;
            if progress.elapsed() >= Duration::from_secs(5) {
                record(
                    self.log,
                    &format!("Downloading {name}: {} MiB", size / (1024 * 1024)),
                )?;
                progress = Instant::now();
            }
        }
        ensure!(
            size > 0 && expected.is_none_or(|expected| size == expected),
            "Incomplete model artifact: {name}"
        );
        output.flush().await?;
        output.sync_all().await?;
        drop(output);
        fs::rename(&partial.0, &destination)?;
        Ok(Some(Artifact {
            name: name.into(),
            size,
        }))
    }
}

fn safe_name(name: &str) -> bool {
    !name.is_empty()
        && name.len() <= 200
        && !name.starts_with('.')
        && name
            .bytes()
            .all(|c| c.is_ascii_alphanumeric() || b"._-".contains(&c))
}

fn supported(name: &str) -> bool {
    name == "config.json"
        || name == "tokenizer.json"
        || OPTIONAL.contains(&name)
        || name.ends_with(".safetensors")
}

fn weight_files(snapshot: &Path) -> Result<BTreeSet<String>> {
    let index = snapshot.join("model.safetensors.index.json");
    if index.exists() {
        let metadata: serde_json::Value = serde_json::from_str(&fs::read_to_string(index)?)?;
        let map = metadata["weight_map"]
            .as_object()
            .context("Invalid weight map")?;
        ensure!(!map.is_empty(), "Model weight map is empty");
        map.values()
            .map(|name| Ok(name.as_str().context("Invalid shard name")?.to_owned()))
            .collect()
    } else {
        Ok(BTreeSet::from(["model.safetensors".into()]))
    }
}

fn validate_complete(snapshot: &Path, files: &[Artifact]) -> Result<()> {
    preflight::model(snapshot)?;
    for name in ["config.json", "tokenizer.json"]
        .into_iter()
        .map(String::from)
        .chain(weight_files(snapshot)?)
    {
        ensure!(
            files.iter().any(|file| file.name == name && file.size > 0)
                && snapshot.join(&name).is_file(),
            "Model snapshot is incomplete: {name}"
        );
    }
    Ok(())
}

fn record(log: &Path, message: &str) -> Result<()> {
    writeln!(security::private_file(log, true)?, "cook: {message}")?;
    Ok(())
}

struct Partial(PathBuf);

impl Partial {
    fn is_name(name: &str) -> bool {
        name.strip_prefix('.')
            .and_then(|s| s.strip_suffix(".partial"))
            .is_some_and(|s| s.len() == 64 && s.bytes().all(|c| c.is_ascii_hexdigit()))
    }

    fn new(directory: &Path) -> Result<Self> {
        Ok(Self(
            directory.join(format!(".{}.partial", security::random_key()?)),
        ))
    }
}

impl Drop for Partial {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.0);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::{
        Router,
        extract::{Request, State},
        http::StatusCode,
        response::{IntoResponse, Response},
    };
    use std::sync::{
        Arc,
        atomic::{AtomicBool, AtomicUsize, Ordering},
    };

    #[derive(Clone, Default)]
    struct Hub {
        requests: Arc<AtomicUsize>,
        fail_weight: Arc<AtomicBool>,
        block_weight: Arc<AtomicBool>,
        weight_started: Arc<AtomicBool>,
    }

    async fn serve(State(hub): State<Hub>, request: Request) -> Response {
        hub.requests.fetch_add(1, Ordering::SeqCst);
        assert!(
            request
                .uri()
                .path()
                .contains(&format!("/resolve/{}/", "d".repeat(40)))
        );
        let name = request.uri().path().rsplit('/').next().unwrap();
        match name {
            "config.json" => {
                r#"{"model_type":"lfm3","architectures":["Lfm3ForCausalLM"]}"#.into_response()
            }
            "tokenizer.json" => "tokenizer bytes".into_response(),
            "model.safetensors.index.json" => {
                r#"{"weight_map":{"weight":"model-1.safetensors"}}"#.into_response()
            }
            "model-1.safetensors" => {
                hub.weight_started.store(true, Ordering::SeqCst);
                if hub.block_weight.load(Ordering::SeqCst) {
                    return std::future::pending().await;
                }
                if hub.fail_weight.load(Ordering::SeqCst) {
                    return StatusCode::SERVICE_UNAVAILABLE.into_response();
                }
                vec![42u8; 256 * 1024].into_response()
            }
            _ => StatusCode::NOT_FOUND.into_response(),
        }
    }

    fn recipe(home: &Path) -> Recipe {
        let mut value: toml::Value =
            toml::from_str(include_str!("../cookbooks/models/lfm3.toml")).unwrap();
        value["model"]["id"] = "cook-tests/download-model".into();
        value["model"]["revision"] = "d".repeat(40).into();
        security::private_dir(&home.join("cookbooks/models")).unwrap();
        security::write(
            &home.join("cookbooks/models/lfm3.toml"),
            &toml::to_string(&value).unwrap(),
        )
        .unwrap();
        Recipe::load(home, &crate::ModelName::lfm3()).unwrap()
    }

    #[tokio::test]
    async fn cook_downloads_shards_retries_failures_and_reuses_complete_snapshots_offline() {
        let home = tempfile::tempdir().unwrap();
        let recipe = recipe(home.path());
        let hub = Hub::default();
        hub.fail_weight.store(true, Ordering::SeqCst);
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let origin = format!("http://{}", listener.local_addr().unwrap());
        let state = hub.clone();
        let server = tokio::spawn(async move {
            axum::serve(listener, Router::new().fallback(serve).with_state(state))
                .await
                .unwrap()
        });
        let client = reqwest::Client::builder().no_proxy().build().unwrap();
        let log = home.path().join("test.log");
        let snapshot = home
            .path()
            .join("models/cook-tests/download-model")
            .join("d".repeat(40));
        assert!(
            acquire_with_client(&recipe, home.path(), &log, &client, &origin)
                .await
                .is_err()
        );
        assert!(!snapshot.join("complete.json").exists());
        assert!(!snapshot.join("model-1.safetensors").exists());
        hub.fail_weight.store(false, Ordering::SeqCst);
        assert_eq!(
            acquire_with_client(&recipe, home.path(), &log, &client, &origin)
                .await
                .unwrap(),
            snapshot
        );
        assert_eq!(
            fs::read(snapshot.join("model-1.safetensors")).unwrap(),
            vec![42u8; 256 * 1024]
        );
        assert!(snapshot.join("complete.json").exists());
        assert!(!snapshot.join("model.safetensors").exists());
        let requests = hub.requests.load(Ordering::SeqCst);
        server.abort();
        acquire_with_client(&recipe, home.path(), &log, &client, &origin)
            .await
            .unwrap();
        assert_eq!(hub.requests.load(Ordering::SeqCst), requests);
        assert!(fs::read_dir(&snapshot).unwrap().all(|entry| {
            !entry
                .unwrap()
                .file_name()
                .to_string_lossy()
                .ends_with(".partial")
        }));
    }

    #[tokio::test]
    async fn cancelling_acquisition_never_publishes_an_incomplete_snapshot() {
        let home = tempfile::tempdir().unwrap();
        let recipe = recipe(home.path());
        let hub = Hub::default();
        hub.block_weight.store(true, Ordering::SeqCst);
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let origin = format!("http://{}", listener.local_addr().unwrap());
        let state = hub.clone();
        let server = tokio::spawn(async move {
            axum::serve(listener, Router::new().fallback(serve).with_state(state))
                .await
                .unwrap()
        });
        let client = reqwest::Client::builder().no_proxy().build().unwrap();
        let result = tokio::time::timeout(
            Duration::from_millis(200),
            acquire_with_client(
                &recipe,
                home.path(),
                &home.path().join("test.log"),
                &client,
                &origin,
            ),
        )
        .await;
        assert!(result.is_err());
        assert!(hub.weight_started.load(Ordering::SeqCst));
        let snapshot = home
            .path()
            .join("models/cook-tests/download-model")
            .join("d".repeat(40));
        assert!(!snapshot.join("complete.json").exists());
        assert!(!snapshot.join("model-1.safetensors").exists());
        server.abort();
    }

    #[tokio::test]
    async fn truncated_downloads_are_not_published_or_left_as_cached_files() {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        let home = tempfile::tempdir().unwrap();
        let recipe = recipe(home.path());
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let origin = format!("http://{}", listener.local_addr().unwrap());
        let server = tokio::spawn(async move {
            let (mut stream, _) = listener.accept().await.unwrap();
            let mut buffer = [0; 4096];
            let received = stream.read(&mut buffer).await.unwrap();
            assert!(received > 0);
            stream.write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 100000\r\nConnection: close\r\n\r\npartial weight bytes").await.unwrap();
            stream.shutdown().await.unwrap();
        });
        let client = reqwest::Client::builder().no_proxy().build().unwrap();
        let source = home.path().join("absent-cache");
        let log = home.path().join("test.log");
        let fetch = Fetch {
            recipe: &recipe,
            client: &client,
            origin: &origin,
            snapshot: home.path(),
            source: &source,
            log: &log,
        };
        assert!(fetch.file("model.safetensors", true).await.is_err());
        server.await.unwrap();
        assert!(!home.path().join("model.safetensors").exists());
        assert!(fs::read_dir(home.path()).unwrap().all(|entry| {
            !entry
                .unwrap()
                .file_name()
                .to_string_lossy()
                .ends_with(".partial")
        }));
    }
}
