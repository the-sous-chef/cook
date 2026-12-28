//! Cook owns model acquisition; engines receive a complete local snapshot.

pub(crate) mod auth;
#[cfg(test)]
mod recovery_tests;
mod transfer;

use std::{
    collections::BTreeSet,
    fs,
    os::unix::fs::MetadataExt,
    path::{Path, PathBuf},
    time::Duration,
};

use anyhow::{Context, Result, ensure};
use fs2::FileExt;
use serde::{Deserialize, Serialize};
use tokio::{sync::watch, time::sleep};

use crate::{
    controller::Phase,
    engines::Engine,
    gguf, preflight,
    progress::Transfer,
    recipe::{Recipe, Role, Source},
    security,
};

pub(crate) const HF_DIRECTORY: &str = ".huggingface";

const INDEX: &str = "model.safetensors.index.json";
const METADATA: &[&str] = &[
    "config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "generation_config.json",
    "special_tokens_map.json",
    "added_tokens.json",
    "vocab.json",
    "merges.txt",
    "tokenizer.model",
    "chat_template.jinja",
    INDEX,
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

impl Manifest {
    fn read(source: &Source, path: &Path) -> Result<Option<Self>> {
        let Some(text) = security::read(path)? else {
            return Ok(None);
        };
        let manifest: Self =
            serde_json::from_str(&text).context("Invalid cached model manifest")?;
        ensure!(
            manifest.model == source.id && manifest.revision == source.revision,
            "Cached model identity does not match the recipe"
        );
        if let Some(expected) = source.selected_files()? {
            ensure!(
                manifest.files.iter().map(|f| &f.name).eq(&expected),
                "Selected files do not match the recipe"
            );
        } else {
            ensure!(
                manifest.files.iter().all(|f| supported(&f.name)),
                "Unexpected cached model artifact"
            );
        }
        Ok(Some(manifest))
    }
}

pub(crate) fn manifest_size(source: &Source, path: &Path) -> Result<u64> {
    let manifest = Manifest::read(source, path)?.context("Model snapshot is incomplete")?;
    manifest.files.iter().try_fold(0u64, |sum, file| {
        sum.checked_add(file.size).context("Model size overflow")
    })
}

/// Move the recorded snapshot aside so a failed catalog write can restore it.
pub(crate) fn stage_removal(
    mut path: PathBuf,
    source: &Source,
) -> Result<Option<(PathBuf, PathBuf)>> {
    // The catalog is persisted input. Validate it independently of today's recipe.
    source.validate()?;
    for component in ["models"]
        .into_iter()
        .chain(source.id.split('/'))
        .chain([source.snapshot_dir().as_str()])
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
    let selected_files = source.selected_files()?;
    for entry in fs::read_dir(&path)? {
        let entry = entry?;
        let name = entry.file_name();
        let name = name
            .to_str()
            .context("Unexpected filename in model snapshot")?;
        if source.file.is_none() && name == HF_DIRECTORY {
            ensure!(entry.file_type()?.is_dir(), "Unsafe Hugging Face directory");
            continue;
        }
        ensure!(
            entry.file_type()?.is_file()
                && (matches!(name, "complete.json" | "download.lock")
                    || match &selected_files {
                        Some(paths) => paths.iter().any(|p| basename(p) == name),
                        None => supported(name),
                    }
                    || Partial::is_name(name)),
            "Unexpected file in model snapshot: {}",
            entry.path().display()
        );
    }
    let staged = path.with_file_name(format!(".removing-{}", security::random_key()?));
    fs::rename(&path, &staged).context("Cannot move model snapshot for removal")?;
    Ok(Some((path, staged)))
}

pub(crate) struct Snapshot {
    pub path: PathBuf,
    pub draft: Option<PathBuf>,
    pub cached: bool,
}

/// Advertise zero missing bytes only for complete snapshots. Acquisition
/// repeats these checks under the download lock in case files changed.
pub(crate) fn cached(recipe: &Recipe, home: &Path) -> bool {
    let complete = |source: &Source, role: Role| -> Result<bool> {
        let snapshot = source.path(home);
        let Some(manifest) = Manifest::read(source, &snapshot.join("complete.json"))? else {
            return Ok(false);
        };
        if manifest.files.is_empty()
            || !manifest.files.iter().all(|f| {
                fs::symlink_metadata(snapshot.join(basename(&f.name)))
                    .is_ok_and(|stat| stat.is_file() && stat.len() == f.size && f.size > 0)
            })
        {
            return Ok(false);
        }
        validate_complete(
            recipe.engine.as_ref(),
            role,
            source,
            &snapshot,
            &manifest.files,
        )?;
        Ok(true)
    };
    complete(&recipe.model.source, Role::Main).unwrap_or(false)
        && recipe
            .draft
            .as_ref()
            .is_none_or(|d| complete(d, Role::Draft).unwrap_or(false))
}

fn check_space(volume: &Path, missing: u64) -> Result<()> {
    let free = fs2::available_space(volume).context("Cannot determine free model storage")?;
    ensure!(
        missing <= free,
        "Insufficient model storage: need {missing} bytes, {free} available"
    );
    Ok(())
}

// A recipe describes a cold cache. If either snapshot already exists, use
// the actual remaining weight lengths during transfer, including resumed files.
fn check_cold_storage(recipe: &Recipe, home: &Path) -> Result<()> {
    let Some(size) = recipe.requirements.disk_bytes else {
        return Ok(());
    };
    let root = home.join("models");
    security::private_dir(&root)?;
    for source in std::iter::once(&recipe.model.source).chain(&recipe.draft) {
        if source.path(home).try_exists()? {
            return Ok(());
        }
    }
    check_space(&root, size)
}

pub(crate) async fn acquire(
    recipe: &Recipe,
    home: &Path,
    log: &Path,
    phase: &watch::Sender<Phase>,
    hf_token: Option<String>,
) -> Result<Snapshot> {
    check_cold_storage(recipe, home)?;
    phase.send_replace(Phase::Downloading(None));
    let client = http_client(true, reqwest::redirect::Policy::limited(5))?;
    acquire_with_client(
        recipe,
        home,
        log,
        &client,
        "https://huggingface.co",
        hf_token.as_deref(),
        phase,
    )
    .await
}

fn http_client(https_only: bool, redirects: reqwest::redirect::Policy) -> Result<reqwest::Client> {
    Ok(reqwest::Client::builder()
        .https_only(https_only)
        .no_proxy()
        .redirect(redirects)
        .connect_timeout(Duration::from_secs(15))
        .read_timeout(Duration::from_secs(60))
        .build()?)
}

async fn acquire_with_client(
    recipe: &Recipe,
    home: &Path,
    log: &Path,
    client: &reqwest::Client,
    origin: &str,
    token: Option<&str>,
    phase: &watch::Sender<Phase>,
) -> Result<Snapshot> {
    let download = Download {
        home,
        log,
        client,
        origin,
        token,
        phase,
        engine: recipe.engine.as_ref(),
    };
    let (path, mut cached) = download.snapshot(&recipe.model.source, Role::Main).await?;
    let draft = if let Some(source) = &recipe.draft {
        let (path, hit) = download
            .snapshot(source, Role::Draft)
            .await
            .context("Cannot prepare draft model")?;
        cached &= hit;
        Some(path)
    } else {
        None
    };
    Ok(Snapshot {
        path,
        draft,
        cached,
    })
}

#[derive(Clone, Copy)]
struct Download<'a> {
    home: &'a Path,
    log: &'a Path,
    client: &'a reqwest::Client,
    origin: &'a str,
    token: Option<&'a str>,
    phase: &'a watch::Sender<Phase>,
    engine: &'a dyn Engine,
}

impl Download<'_> {
    async fn snapshot(self, source: &Source, role: Role) -> Result<(PathBuf, bool)> {
        let Self {
            home,
            log,
            client,
            origin,
            token,
            phase,
            engine,
        } = self;
        let mut snapshot = home.join("models");
        security::private_dir(&snapshot)?;
        for component in source.id.split('/') {
            snapshot.push(component);
            security::private_dir(&snapshot)?;
        }
        snapshot.push(source.snapshot_dir());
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
        if let Some(manifest) = Manifest::read(source, &manifest_path)? {
            let mut complete = true;
            for artifact in &manifest.files {
                let path = snapshot.join(basename(&artifact.name));
                match fs::metadata(&path) {
                    Ok(metadata)
                        if metadata.is_file()
                            && metadata.len() == artifact.size
                            && artifact.size > 0 => {}
                    _ => {
                        complete = false;
                        let _ = fs::remove_file(path);
                    }
                }
            }
            if complete {
                validate_complete(engine, role, source, &snapshot, &manifest.files)?;
                record(log, "Using cached model snapshot")?;
                return Ok((snapshot, true));
            }
            fs::remove_file(&manifest_path)?;
        }
        record(
            log,
            &format!("Preparing model {} at {}", source.id, source.revision),
        )?;
        let required = engine.required_metadata(role);
        let selected_files = source.selected_files()?;
        let mut fetch = Fetch {
            source,
            selected_files: selected_files.as_deref(),
            hub: http_client(
                origin.starts_with("https:"),
                reqwest::redirect::Policy::none(),
            )?,
            role,
            required,
            client,
            origin,
            token,
            snapshot: &snapshot,
            phase,
            log,
            completed: 0,
            total: None,
        };
        let mut files = Vec::new();
        if let Some(names) = &selected_files {
            let mut inspection = gguf::Inspection::default();
            fetch.total = Some(
                names
                    .iter()
                    .filter(|name| !snapshot.join(basename(name)).is_file())
                    .count(),
            );
            for (index, name) in names.iter().enumerate() {
                let before = fetch.completed;
                files.push(fetch.file(name, true).await?.unwrap());
                let path = snapshot.join(basename(name));
                let check = if name.ends_with(".gguf") {
                    inspection.check(&path, index, names.len())
                } else {
                    engine.check_model(role, &snapshot)
                };
                check.inspect_err(|_| {
                    // Keep earlier shards for a retry. Never remove a pre-existing file.
                    if fetch.completed > before {
                        let _ = fs::remove_file(&path);
                    }
                })?;
            }
        } else {
            for name in fetch.metadata_names().await? {
                if let Some(file) = fetch.file(name, required.contains(&name)).await? {
                    files.push(file);
                }
            }
            // Check metadata before trusting the index to select large shards.
            engine.check_model(role, &snapshot)?;
            let weights = weight_files(&snapshot)?;
            fetch.total = Some(fetch.completed + fetch.missing_weights(&weights));
            for name in weights {
                files.push(fetch.file(&name, true).await?.unwrap());
            }
            validate_complete(engine, role, source, &snapshot, &files)?;
        }
        let manifest = Manifest {
            model: source.id.clone(),
            revision: source.revision.clone(),
            files,
        };
        let temporary = Partial::new(&snapshot)?;
        security::write(&temporary.path, &serde_json::to_string_pretty(&manifest)?)?;
        fs::rename(&temporary.path, &manifest_path)?;
        record(log, "Model snapshot ready for local inference")?;
        Ok((snapshot, false))
    }
}

struct Fetch<'a> {
    // HEAD must see the Hub's weight digest before the redirect to storage.
    hub: reqwest::Client,
    source: &'a Source,
    selected_files: Option<&'a [String]>,
    role: Role,
    required: &'static [&'static str],
    client: &'a reqwest::Client,
    origin: &'a str,
    token: Option<&'a str>,
    snapshot: &'a Path,
    phase: &'a watch::Sender<Phase>,
    log: &'a Path,
    completed: usize,
    total: Option<usize>,
}

impl Fetch<'_> {
    async fn request(&self, mut request: reqwest::RequestBuilder) -> Result<reqwest::Response> {
        if let Some(token) = self.token {
            request = request.bearer_auth(token);
        }
        let response = request.send().await.map_err(reqwest::Error::without_url)?;
        // Do not mistake a storage provider's expired redirect for a Hub login error.
        if response.status().is_client_error()
            && response.url().origin().ascii_serialization() == self.origin
        {
            auth::check_access(&response, &self.source.id, self.token.is_some())?;
        }
        Ok(response)
    }

    async fn inventory(&self) -> Result<BTreeSet<String>> {
        #[derive(Deserialize)]
        struct Listing {
            siblings: Vec<Entry>,
        }
        #[derive(Deserialize)]
        struct Entry {
            rfilename: String,
        }

        let mut response = self
            .request(self.client.get(format!(
                "{}/api/models/{}/revision/{}?expand=siblings",
                self.origin, self.source.id, self.source.revision
            )))
            .await?
            .error_for_status()
            .map_err(reqwest::Error::without_url)?;
        let mut bytes = Vec::new();
        while let Some(chunk) = response
            .chunk()
            .await
            .map_err(reqwest::Error::without_url)?
        {
            ensure!(
                bytes.len() + chunk.len() <= 2 * 1024 * 1024,
                "Model listing is too large"
            );
            bytes.extend_from_slice(&chunk);
        }
        let listing: Listing = serde_json::from_slice(&bytes)?;
        let names: BTreeSet<_> = listing
            .siblings
            .into_iter()
            .map(|entry| entry.rfilename)
            .filter(|name| supported(name))
            .collect();
        ensure!(
            self.required.iter().all(|name| names.contains(*name))
                && (names.contains(INDEX) || names.contains("model.safetensors")),
            "Incomplete model listing"
        );
        Ok(names)
    }

    fn missing_weights(&self, weights: &BTreeSet<String>) -> usize {
        weights
            .iter()
            .filter(|name| !self.snapshot.join(name).is_file())
            .count()
    }

    async fn metadata_names(&mut self) -> Result<Vec<&'static str>> {
        let mut names = match self.role {
            Role::Main => METADATA.to_vec(),
            Role::Draft => vec!["config.json", INDEX],
        };
        let cached = |name: &str| self.snapshot.join(name).is_file();
        if names.iter().all(|name| cached(name)) {
            return Ok(names);
        }
        // A listing gives us a count up front. If unavailable, probe each
        // optional file and start showing the count once we know the weights.
        let listed = match tokio::time::timeout(Duration::from_secs(5), self.inventory()).await {
            Ok(Ok(listed)) => listed,
            Ok(Err(error)) if error.is::<auth::Denied>() => return Err(error),
            _ => return Ok(names),
        };
        names.retain(|name| cached(name) || listed.contains(*name));
        let missing = names.iter().filter(|name| !cached(name)).count();
        let missing_weights = if listed.contains(INDEX) && !cached(INDEX) {
            // Repositories may include alternative weights alongside the shards.
            // Only the index can disambiguate multiple candidates.
            let mut candidates = listed.iter().filter(|name| name.ends_with(".safetensors"));
            match (candidates.next(), candidates.next()) {
                (Some(name), None) => usize::from(!cached(name)),
                _ => {
                    self.file(INDEX, true).await?;
                    self.missing_weights(&weight_files(self.snapshot)?)
                }
            }
        } else {
            self.missing_weights(&weight_files(self.snapshot)?)
        };
        self.total = Some(missing + missing_weights);
        Ok(names)
    }

    async fn file(&mut self, name: &str, required: bool) -> Result<Option<Artifact>> {
        ensure!(
            match self.selected_files {
                Some(paths) => paths.iter().any(|p| p == name),
                None => supported(name),
            },
            "Unsupported model artifact: {name}"
        );
        let destination = self.snapshot.join(basename(name));
        if let Some(file) = security::open_readonly(&destination)? {
            let size = file.metadata()?.len();
            ensure!(size > 0, "Cached model artifact is empty: {name}");
            return Ok(Some(Artifact {
                name: name.into(),
                size,
            }));
        }
        record(self.log, &format!("Downloading model artifact {name}"))?;
        // Reset the previous file's counters while waiting for this response.
        let mut transfer = Transfer {
            filename: match self.role {
                Role::Main => name.into(),
                Role::Draft => format!("draft/{name}"),
            },
            position: self.total.map(|count| (self.completed + 1, count)),
            ..Transfer::default()
        };
        self.phase
            .send_replace(Phase::Downloading(Some(transfer.clone())));
        let Some(size) = self
            .download(name, required, &mut transfer)
            .await
            .with_context(|| format!("Cannot download {name}"))?
        else {
            self.total = self.total.map(|count| count - 1);
            return Ok(None);
        };
        self.completed += 1;
        Ok(Some(Artifact {
            name: name.into(),
            size,
        }))
    }
}

pub(crate) fn basename(file: &str) -> &str {
    file.rsplit('/').next().unwrap()
}

pub(crate) fn safe_name(name: &str) -> bool {
    !name.is_empty()
        && name.len() <= 200
        && !name.starts_with('.')
        && name
            .bytes()
            .all(|c| c.is_ascii_alphanumeric() || b"._-".contains(&c))
}

fn supported(name: &str) -> bool {
    safe_name(name) && (METADATA.contains(&name) || name.ends_with(".safetensors"))
}

fn weight_files(snapshot: &Path) -> Result<BTreeSet<String>> {
    let index = snapshot.join(INDEX);
    if index.exists() {
        let metadata: serde_json::Value = serde_json::from_str(&preflight::read_text(&index)?)?;
        let map = metadata["weight_map"]
            .as_object()
            .context("Invalid weight map")?;
        ensure!(!map.is_empty(), "Model weight map is empty");
        map.values()
            .map(|name| {
                let name = name.as_str().context("Invalid shard name")?;
                ensure!(
                    safe_name(name) && name.ends_with(".safetensors"),
                    "Invalid shard name"
                );
                Ok(name.to_owned())
            })
            .collect()
    } else {
        Ok(BTreeSet::from(["model.safetensors".into()]))
    }
}

fn validate_complete(
    engine: &dyn Engine,
    role: Role,
    source: &Source,
    snapshot: &Path,
    files: &[Artifact],
) -> Result<()> {
    engine.check_model(role, snapshot)?;
    if source.file.is_some() {
        return Ok(());
    }
    for name in engine
        .required_metadata(role)
        .iter()
        .copied()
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
    crate::logs::append(log, format!("cook: {message}\n").as_bytes())
}

struct Partial {
    path: PathBuf,
    resumable: bool,
}

impl Partial {
    fn is_name(name: &str) -> bool {
        name.strip_prefix('.')
            .and_then(|s| s.strip_suffix(".partial"))
            .is_some_and(|s| s.len() == 64 && s.bytes().all(|c| c.is_ascii_hexdigit()))
    }

    fn new(directory: &Path) -> Result<Self> {
        Ok(Self {
            path: directory.join(format!(".{}.partial", security::random_key()?)),
            resumable: false,
        })
    }

    fn weight(directory: &Path, name: &str, sha256: &str) -> Self {
        use sha2::{Digest, Sha256};
        let id = Sha256::digest(format!("{name}\0{sha256}"));
        Self {
            path: directory.join(format!(".{id:x}.partial")),
            resumable: true,
        }
    }
}

impl Drop for Partial {
    fn drop(&mut self) {
        if !self.resumable {
            let _ = fs::remove_file(&self.path);
        }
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

    fn weight_headers(revision: &str, bytes: &[u8]) -> Response {
        use sha2::{Digest, Sha256};
        (
            StatusCode::FOUND,
            [
                ("x-repo-commit", revision.to_owned()),
                ("x-linked-size", bytes.len().to_string()),
                ("x-linked-etag", format!("\"{:x}\"", Sha256::digest(bytes))),
                ("location", "/storage".to_owned()),
            ],
        )
            .into_response()
    }

    fn weight_response(
        req: &Request,
        revision: &str,
        bytes: Vec<u8>,
        count: &AtomicUsize,
    ) -> Response {
        if req.method() == "HEAD" {
            weight_headers(revision, &bytes)
        } else {
            count.fetch_add(1, Ordering::SeqCst);
            bytes.into_response()
        }
    }

    #[derive(Clone, Default)]
    struct Hub {
        requests: Arc<AtomicUsize>,
        no_listing: bool,
        authenticated: bool,
        alternative_weights: bool,
        positions: Option<watch::Receiver<Phase>>,
        fail_weight: Arc<AtomicBool>,
        block_weight: Arc<AtomicBool>,
        weight_started: Arc<AtomicBool>,
    }

    async fn serve(State(hub): State<Hub>, request: Request) -> Response {
        let expected = hub.authenticated.then_some("Bearer fixture-token");
        assert_eq!(
            request
                .headers()
                .get("authorization")
                .map(|v| v.to_str().unwrap()),
            expected
        );
        if request.method() == "HEAD" {
            assert!(request.uri().path().ends_with("model-1.safetensors"));
            return weight_headers(&"d".repeat(40), &vec![42u8; 256 * 1024]);
        }
        hub.requests.fetch_add(1, Ordering::SeqCst);
        if request.uri().path().starts_with("/api/models/") {
            assert_eq!(
                request.uri().path_and_query().unwrap().as_str(),
                format!(
                    "/api/models/cook-tests/download-model/revision/{}?expand=siblings",
                    "d".repeat(40)
                )
            );
            if hub.no_listing {
                return StatusCode::SERVICE_UNAVAILABLE.into_response();
            }
            let mut files = vec![
                "README.md",
                "config.json",
                "tokenizer.json",
                INDEX,
                "model-1.safetensors",
            ];
            if hub.alternative_weights {
                files.push("alternative.safetensors");
            }
            let siblings: Vec<_> = files
                .into_iter()
                .map(|name| serde_json::json!({"rfilename": name}))
                .collect();
            return axum::Json(serde_json::json!({ "siblings": siblings })).into_response();
        }
        assert!(
            request
                .uri()
                .path()
                .contains(&format!("/resolve/{}/", "d".repeat(40)))
        );
        let name = request.uri().path().rsplit('/').next().unwrap();
        if let Some(phase) = &hub.positions {
            let Phase::Downloading(Some(transfer)) = &*phase.borrow() else {
                panic!("Expected progress before requesting {name}");
            };
            assert_eq!(transfer.filename, name);
            match (name, hub.alternative_weights) {
                ("config.json", false) => assert_eq!(transfer.position, Some((1, 4))),
                ("tokenizer.json", false) => assert_eq!(transfer.position, Some((2, 4))),
                (INDEX, false) => assert_eq!(transfer.position, Some((3, 4))),
                ("config.json", true) => assert_eq!(transfer.position, Some((2, 4))),
                ("tokenizer.json", true) => assert_eq!(transfer.position, Some((3, 4))),
                _ => {}
            }
        }
        match name {
            "config.json" => {
                r#"{"model_type":"lfm3","architectures":["Lfm3ForCausalLM"]}"#.into_response()
            }
            "tokenizer.json" => "tokenizer bytes".into_response(),
            "model.safetensors.index.json" => {
                r#"{"weight_map":{"a":"model-1.safetensors","b":"model-1.safetensors"}}"#
                    .into_response()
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

    #[test]
    fn cold_space_check_does_not_charge_for_cached_or_partial_snapshots() {
        let home = tempfile::tempdir().unwrap();
        let home = home.path();
        let mut recipe = Recipe::load(home, &"qwen4".parse().unwrap()).unwrap();
        recipe.requirements.disk_bytes = Some(u64::MAX);
        assert!(
            check_cold_storage(&recipe, home)
                .unwrap_err()
                .to_string()
                .contains("Insufficient model storage")
        );
        security::private_dir(&recipe.draft.as_ref().unwrap().path(home)).unwrap();
        check_cold_storage(&recipe, home).unwrap();
        let mut mlx = Recipe::load(home, &"qwen4-mlx".parse().unwrap()).unwrap();
        mlx.requirements.disk_bytes = Some(u64::MAX);
        security::private_dir(&recipe.model.source.path(home)).unwrap();
        check_cold_storage(&mlx, home).unwrap();
    }

    pub(super) fn recipe(home: &Path) -> Recipe {
        let mut value: toml::Value =
            toml::from_str(include_str!("../cookbooks/models/lfm3/lfm3.toml")).unwrap();
        value["model"]["id"] = "cook-tests/download-model".into();
        value["model"]["revision"] = "d".repeat(40).into();
        security::private_dir(&home.join("cookbooks/models/lfm3")).unwrap();
        security::write(
            &home.join("cookbooks/models/lfm3/lfm3.toml"),
            &toml::to_string(&value).unwrap(),
        )
        .unwrap();
        Recipe::load(home, &crate::ModelName::lfm3()).unwrap()
    }

    #[tokio::test]
    async fn hub_errors_explain_login_and_gated_access_without_echoing_secrets() {
        for (status, code, token, listing, hint) in [
            (
                StatusCode::UNAUTHORIZED,
                "",
                None,
                true,
                "Run 'hf auth login'",
            ),
            (
                StatusCode::UNAUTHORIZED,
                "",
                Some("fixture-secret"),
                false,
                "Update 'HF_TOKEN'",
            ),
            (
                StatusCode::FORBIDDEN,
                "GatedRepo",
                Some("fixture-secret"),
                false,
                "Request access",
            ),
            (StatusCode::FORBIDDEN, "", None, true, "Check permissions"),
            (
                StatusCode::NOT_FOUND,
                "RepoNotFound",
                None,
                true,
                "repository name",
            ),
        ] {
            let home = tempfile::tempdir().unwrap();
            let recipe = recipe(home.path());
            let requests = Arc::new(AtomicUsize::new(0));
            let count = requests.clone();
            let app = Router::new().fallback(move |request: Request| {
                count.fetch_add(1, Ordering::SeqCst);
                async move {
                    if !listing && request.uri().path().starts_with("/api/") {
                        return StatusCode::SERVICE_UNAVAILABLE.into_response();
                    }
                    (
                        status,
                        [
                            ("x-error-code", code),
                            ("x-error-message", "private-header"),
                        ],
                        "private-body",
                    )
                        .into_response()
                }
            });
            let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
            let origin = format!("http://{}", listener.local_addr().unwrap());
            let server = tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
            let client = reqwest::Client::builder().no_proxy().build().unwrap();
            let phase = watch::channel(Phase::Downloading(None)).0;
            let log = home.path().join("test.log");
            let error =
                acquire_with_client(&recipe, home.path(), &log, &client, &origin, token, &phase)
                    .await
                    .err()
                    .unwrap();
            server.abort();
            assert_eq!(requests.load(Ordering::SeqCst), if listing { 1 } else { 2 });
            assert_eq!(
                error.downcast_ref::<reqwest::Error>().unwrap().status(),
                Some(status)
            );
            let message = format!("{error:#}");
            assert!(message.contains(hint), "{message}");
            assert!(message.contains("https://huggingface.co/cook-tests/download-model"));
            for private in ["fixture-secret", "private-header", "private-body", &origin] {
                assert!(!message.contains(private));
                assert!(!fs::read_to_string(&log).unwrap().contains(private));
            }
        }
    }

    #[tokio::test]
    async fn redirected_storage_error_hides_signed_url_and_skips_login_advice() {
        let storage = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let location = format!(
            "http://{}/blob?signature=private-signature",
            storage.local_addr().unwrap()
        );
        let store = Router::new().fallback(|request: Request| async move {
            assert!(!request.headers().contains_key("authorization"));
            StatusCode::FORBIDDEN
        });
        let storage = tokio::spawn(async move { axum::serve(storage, store).await.unwrap() });
        let hub = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let origin = format!("http://{}", hub.local_addr().unwrap());
        let redirect = Router::new().fallback(move || {
            let response = axum::response::Redirect::temporary(&location);
            async move { response }
        });
        let hub = tokio::spawn(async move { axum::serve(hub, redirect).await.unwrap() });
        let home = tempfile::tempdir().unwrap();
        let recipe = recipe(home.path());
        let client = reqwest::Client::builder().no_proxy().build().unwrap();
        let phase = watch::channel(Phase::Downloading(None)).0;
        let log = home.path().join("test.log");
        let error = acquire_with_client(
            &recipe,
            home.path(),
            &log,
            &client,
            &origin,
            Some("fixture-secret"),
            &phase,
        )
        .await
        .err()
        .unwrap();
        storage.abort();
        hub.abort();
        let message = format!("{error:#}");
        assert!(message.contains("403"), "{message}");
        assert!(!message.contains("private-signature"));
        assert!(!message.contains("hf auth login"));
    }

    #[tokio::test]
    async fn cook_downloads_shards_retries_failures_and_reuses_complete_snapshots_offline() {
        check_download_and_retry(false).await;
    }

    #[tokio::test]
    async fn download_count_excludes_weights_outside_the_index() {
        check_download_and_retry(true).await;
    }

    async fn check_download_and_retry(alternative_weights: bool) {
        let home = tempfile::tempdir().unwrap();
        let recipe = recipe(home.path());
        let (phase, updates) = watch::channel(Phase::Downloading(None));
        let hub = Hub {
            alternative_weights,
            authenticated: true,
            positions: Some(updates),
            ..Hub::default()
        };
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
            acquire_with_client(
                &recipe,
                home.path(),
                &log,
                &client,
                &origin,
                Some("fixture-token"),
                &phase
            )
            .await
            .is_err()
        );
        assert!(!snapshot.join("complete.json").exists());
        assert!(!snapshot.join("model-1.safetensors").exists());
        let Phase::Downloading(Some(transfer)) = phase.borrow().clone() else {
            panic!("Expected progress for failed weight");
        };
        assert_eq!(transfer.position, Some((4, 4)));
        assert_eq!(hub.requests.load(Ordering::SeqCst), 8); // 3 transient retries
        hub.fail_weight.store(false, Ordering::SeqCst);
        assert_eq!(
            acquire_with_client(
                &recipe,
                home.path(),
                &log,
                &client,
                &origin,
                Some("fixture-token"),
                &phase
            )
            .await
            .unwrap()
            .path,
            snapshot
        );
        let Phase::Downloading(Some(transfer)) = phase.borrow().clone() else {
            panic!("Expected progress for retry");
        };
        assert_eq!(transfer.position, Some((1, 1)));
        assert_eq!(hub.requests.load(Ordering::SeqCst), 10);
        assert_eq!(
            fs::read(snapshot.join("model-1.safetensors")).unwrap(),
            vec![42u8; 256 * 1024]
        );
        assert!(snapshot.join("complete.json").exists());
        assert!(!snapshot.join("model.safetensors").exists());
        let requests = hub.requests.load(Ordering::SeqCst);
        server.abort();
        acquire_with_client(
            &recipe,
            home.path(),
            &log,
            &client,
            &origin,
            Some("fixture-token"),
            &phase,
        )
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
        let hub = Hub {
            no_listing: true,
            ..Hub::default()
        };
        let (phase, _) = watch::channel(Phase::Downloading(None));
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
                None,
                &phase,
            ),
        )
        .await;
        assert!(result.is_err());
        assert!(hub.weight_started.load(Ordering::SeqCst));
        let Phase::Downloading(Some(transfer)) = phase.borrow().clone() else {
            panic!("Expected progress after falling back to probing optional files");
        };
        assert_eq!(transfer.position, Some((4, 4)));
        let snapshot = home
            .path()
            .join("models/cook-tests/download-model")
            .join("d".repeat(40));
        assert!(!snapshot.join("complete.json").exists());
        assert!(!snapshot.join("model-1.safetensors").exists());
        server.abort();
    }

    #[tokio::test]
    async fn download_progress_names_the_file_before_and_during_transfer() {
        use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};

        let home = tempfile::tempdir().unwrap();
        let recipe = recipe(home.path());
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let origin = format!("http://{}", listener.local_addr().unwrap());
        let (phase, mut updates) = watch::channel(Phase::Preparing(recipe.engine.name()));
        let server = tokio::spawn(async move {
            let (mut stream, _) = listener.accept().await.unwrap();
            let mut headers = BufReader::new(&mut stream).lines();
            while headers
                .next_line()
                .await
                .unwrap()
                .is_some_and(|line| !line.is_empty())
            {}
            updates.changed().await.unwrap();
            let model = crate::ModelName::lfm3();
            let Phase::Downloading(Some(start)) = updates.borrow().clone() else {
                panic!("missing filename before the response");
            };
            assert_eq!(
                start.message(&model),
                "Downloading lfm3  [2/8] tokenizer.json"
            );
            stream
                .write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 10\r\n\r\n")
                .await
                .unwrap();
            sleep(Duration::from_millis(300)).await;
            stream.write_all(b"123456").await.unwrap();
            updates.changed().await.unwrap();
            let Phase::Downloading(Some(part)) = updates.borrow().clone() else {
                panic!("missing download progress");
            };
            assert_eq!((part.bytes, part.total), (6, Some(10)));
            assert!(
                part.message(&model)
                    .starts_with("Downloading lfm3  [2/8] tokenizer.json  6 B / 10 B  60%")
            );
            stream.write_all(b"7890").await.unwrap();
        });
        let client = reqwest::Client::builder().no_proxy().build().unwrap();
        let log = home.path().join("test.log");
        let mut fetch = Fetch {
            source: &recipe.model.source,
            selected_files: None,
            hub: client.clone(),
            role: Role::Main,
            required: recipe.engine.required_metadata(Role::Main),
            client: &client,
            origin: &origin,
            token: None,
            snapshot: home.path(),
            phase: &phase,
            log: &log,
            completed: 1,
            total: Some(8),
        };
        tokio::time::timeout(Duration::from_secs(5), fetch.file("tokenizer.json", true))
            .await
            .unwrap()
            .unwrap();
        server.await.unwrap();
    }

    #[tokio::test]
    async fn basalt_pulls_only_the_pack_and_checks_it_on_cache_hits() {
        use crate::{engines::basalt, history::History};
        let home = tempfile::tempdir().unwrap();
        let root = home.path();
        let recipe = Recipe::load(root, &"qwen4-basalt".parse().unwrap()).unwrap();
        let source = &recipe.model.source;
        let name = source.file.as_deref().unwrap();
        let path = source.path(root);
        let pack = path.join(name);
        let wanted = format!("/{}/resolve/{}/{name}", source.id, source.revision);
        let attempts = Arc::new(AtomicUsize::new(0));
        let count = attempts.clone();
        let revision = source.revision.clone();
        let app = Router::new().fallback(move |request: Request| {
            assert_eq!(request.uri().path(), wanted);
            let bytes = if count.load(Ordering::SeqCst) == 0 {
                b"invalid pack".to_vec()
            } else {
                basalt::fixture()
            };
            let response = weight_response(&request, &revision, bytes, &count);
            async move { response }
        });
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let origin = format!("http://{}", listener.local_addr().unwrap());
        let server = tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
        let log = root.join("test.log");
        let phase = watch::channel(Phase::Downloading(None)).0;
        let client = reqwest::Client::builder().no_proxy().build().unwrap();
        let acquire = || acquire_with_client(&recipe, root, &log, &client, &origin, None, &phase);
        assert!(acquire().await.is_err());
        assert!(!pack.exists() && !path.join("complete.json").exists());
        assert!(!acquire().await.unwrap().cached);
        server.abort();
        assert!(acquire().await.unwrap().cached);
        assert_eq!(attempts.load(Ordering::SeqCst), 2);
        let history = History::load(root).unwrap();
        assert_eq!(
            history.pulled(&recipe, &path).unwrap(),
            basalt::fixture().len() as u64
        );
        let listing = serde_json::to_value(history.details([])).unwrap();
        assert_eq!(listing[0]["engine"], "basalt");
        assert_eq!(listing[0]["file"], name);
        assert_eq!(listing[0]["quantization"]["method"], "NVFP4");
        assert_eq!(listing[0]["context_length"], 8192);
        assert!(!root.join("runtimes").exists());
        let mut damaged = basalt::fixture();
        *damaged.last_mut().unwrap() ^= 1;
        fs::write(&pack, damaged).unwrap();
        assert!(acquire().await.is_err());
        history.remove(&recipe.name, None, []).unwrap();
        assert!(!path.exists());
    }

    #[tokio::test]
    async fn gguf_pulls_only_the_selected_file_and_keeps_variant_lifetimes_separate() {
        use crate::history::History;
        let home = tempfile::tempdir().unwrap();
        let root = home.path();
        let first = Recipe::load(root, &"qwen3".parse().unwrap()).unwrap();
        let source = &first.model.source;
        let filename = source.file.as_deref().unwrap();
        let models = root.join("cookbooks/models/other");
        security::private_dir(&models).unwrap();
        let variant =
            include_str!("../cookbooks/models/qwen3/qwen3.toml").replace(filename, "other.gguf");
        security::write(&models.join("other.toml"), &variant).unwrap();
        let mut other = Recipe::load(root, &"other".parse().unwrap()).unwrap();
        other.model.metadata.parameter_size = None;
        let requests = Arc::new(AtomicUsize::new(0));
        let count = requests.clone();
        let base = format!("/{}/resolve/{}", source.id, source.revision);
        let expected = [
            format!("{base}/{filename}"),
            format!("{base}/{filename}"),
            format!("{base}/other.gguf"),
        ];
        let bytes = crate::gguf::fixture();
        let revision = source.revision.clone();
        let app = Router::new().fallback(move |request: Request| {
            let index = count.load(Ordering::SeqCst);
            assert_eq!(request.uri().path(), expected[index]);
            assert_eq!(request.headers()["authorization"], "Bearer fixture-token");
            let bytes = if index == 0 {
                b"bad response".to_vec()
            } else {
                bytes.clone()
            };
            let response = weight_response(&request, &revision, bytes, &count);
            async move { response }
        });
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let origin = format!("http://{}", listener.local_addr().unwrap());
        let server = tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
        let client = reqwest::Client::builder().no_proxy().build().unwrap();
        let phase = watch::channel(Phase::Downloading(None)).0;
        let log = root.join("test.log");
        let acquire = |recipe| {
            acquire_with_client(
                recipe,
                root,
                &log,
                &client,
                &origin,
                Some("fixture-token"),
                &phase,
            )
        };
        let path = source.path(root);
        assert!(acquire(&first).await.is_err());
        assert!(!path.join(filename).exists());
        assert!(!path.join("complete.json").exists());
        let history = History::load(root).unwrap();
        for recipe in [&first, &other] {
            let snapshot = acquire(recipe).await.unwrap();
            assert!(!snapshot.cached);
            assert_eq!(history.pulled(recipe, &snapshot.path).unwrap(), 256);
            assert!(!snapshot.path.join("config.json").exists());
            assert!(acquire(recipe).await.unwrap().cached);
        }
        assert_eq!(requests.load(Ordering::SeqCst), 3);
        server.abort();
        let second = other.model.source.path(root);
        let history = History::load(root).unwrap();
        let models = serde_json::to_value(history.details([])).unwrap();
        assert_eq!(models[0]["engine"], "llama.cpp");
        assert_eq!(models[0]["file"], filename);
        assert_eq!(models[0]["quantization"]["method"], "Q8_0");
        // The recipe can override the embedded GGUF size label.
        assert_eq!(models[0]["parameter_size"], "0.6B");
        assert_eq!(models[1]["parameter_size"], "600M");
        assert_eq!(models[0]["context_length"], 8192);
        assert_eq!(models[1]["file"], "other.gguf");
        history.remove(&other.name, None, []).unwrap();
        assert!(!second.exists());
        assert!(acquire(&first).await.unwrap().cached);
        let mut alias = Recipe::load(root, &first.name).unwrap();
        alias.name = "alias".parse().unwrap();
        history.pulled(&alias, &path).unwrap();
        history.remove(&alias.name, None, []).unwrap();
        assert!(path.join(filename).exists());

        // Even a same-size replacement must pass the header check.
        fs::write(path.join(filename), [0; 256]).unwrap();
        assert!(
            acquire(&first)
                .await
                .err()
                .unwrap()
                .to_string()
                .contains("GGUF")
        );
        fs::write(path.join("unexpected.gguf"), "keep").unwrap();
        assert!(history.remove(&first.name, None, []).is_err());
        fs::remove_file(path.join("unexpected.gguf")).unwrap();
        history.remove(&first.name, None, []).unwrap();
        assert!(!path.exists());
    }

    #[tokio::test]
    async fn split_gguf_retries_only_the_failed_shard_then_reuses_and_removes_the_set() {
        use crate::history::History;
        let home = tempfile::tempdir().unwrap();
        let root = home.path();
        let models = root.join("cookbooks/models/qwen4");
        security::private_dir(&models).unwrap();
        security::write(
            &models.join("qwen4-unsloth.toml"),
            include_str!("../cookbooks/models/qwen4/qwen4-unsloth.toml"),
        )
        .unwrap();
        let recipe = Recipe::load(root, &"qwen4-unsloth".parse().unwrap()).unwrap();
        let source = &recipe.model.source;
        let path = source.path(root);
        let first = "Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf";
        let second = "Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf";
        let mut other = source.clone();
        other.file = Some(format!("other/{first}"));
        assert_ne!(path, other.path(root));
        assert!(!source.shares_snapshot(&other));
        assert_eq!(path.parent().unwrap(), root.join("models").join(&source.id));

        let (phase, updates) = watch::channel(Phase::Downloading(None));
        let requests = Arc::new(AtomicUsize::new(0));
        let count = requests.clone();
        let base = format!("/{}/resolve/{}/UD-Q4_K_M", source.id, source.revision);
        let revision = source.revision.clone();
        let app = Router::new().fallback(move |request: Request| {
            let i = count.load(Ordering::SeqCst);
            let (file, position, shard) = match i {
                0 => (first, (1, 2), 0),
                1 => (second, (2, 2), 0), // server returned shard 1 twice
                2 | 3 => (second, (1, 1), 1),
                _ => panic!("Unexpected download"),
            };
            assert_eq!(request.uri().path(), format!("{base}/{file}"));
            let Phase::Downloading(Some(transfer)) = &*updates.borrow() else {
                panic!("Missing GGUF download progress");
            };
            assert_eq!(transfer.position, Some(position));
            let bytes = gguf::shard_fixture(shard, 2, 2);
            let response = weight_response(&request, &revision, bytes, &count);
            async move { response }
        });
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let origin = format!("http://{}", listener.local_addr().unwrap());
        let server = tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
        let client = reqwest::Client::builder().no_proxy().build().unwrap();
        let log = root.join("test.log");
        let acquire = || acquire_with_client(&recipe, root, &log, &client, &origin, None, &phase);

        assert!(acquire().await.is_err());
        assert!(path.join(first).is_file());
        assert!(!path.join(second).exists());
        let manifest = path.join("complete.json");
        assert!(!manifest.exists());
        assert!(!acquire().await.unwrap().cached);
        assert!(!path.join("UD-Q4_K_M").exists());
        let history = History::load(root).unwrap();
        assert_eq!(history.pulled(&recipe, &path).unwrap(), 640);
        let listing = serde_json::to_value(history.details([])).unwrap();
        assert_eq!(listing[0]["file"], format!("UD-Q4_K_M/{first}"));
        assert_eq!(listing[0]["recipe_quantization"], "UD-Q4_K_M");
        assert_eq!(listing[0]["parameter_size"], "35B");
        fs::remove_file(path.join(second)).unwrap();
        assert!(!acquire().await.unwrap().cached);
        assert_eq!(requests.load(Ordering::SeqCst), 4);
        server.abort();
        assert!(acquire().await.unwrap().cached);

        let mut invalid = Manifest::read(source, &manifest).unwrap().unwrap();
        invalid.files.pop();
        security::write(&manifest, &serde_json::to_string(&invalid).unwrap()).unwrap();
        assert!(acquire().await.is_err());
        assert!(history.pulled(&recipe, &path).is_err());
        history.remove(&recipe.name, None, []).unwrap();
        assert!(!path.exists());
    }

    #[tokio::test]
    async fn qwen_downloads_both_revisions_and_recovers_a_failed_draft() {
        let home = tempfile::tempdir().unwrap();
        let recipe = Recipe::load(home.path(), &"qwen4".parse().unwrap()).unwrap();
        let main = &recipe.model.source;
        let draft = recipe.draft.as_ref().unwrap();
        let main_path = main.path(home.path());
        let draft_path = draft.path(home.path());
        let fail = Arc::new(AtomicBool::new(true));
        let flag = fail.clone();
        let mut app = Router::new();
        for (source, config, has_tokenizer) in [
            (
                main,
                serde_json::json!({
                    "model_type":"qwen4_moe", "architectures":["Qwen4MoeForConditionalGeneration"],
                    "quantization":{"bits":4,"mode":"affine"},
                    "text_config":{"hidden_size":2048,"num_hidden_layers":40,"vocab_size":248320}
                }),
                true,
            ),
            (
                draft,
                serde_json::json!({
                    "architectures":["DFlash2DraftModel"],"hidden_size":2048,"vocab_size":248320,
                    "dflash_config":{"block_size":8,"target_layer_ids":[19,23,27,31,35]}
                }),
                false,
            ),
        ] {
            let base = format!("/{}/resolve/{}", source.id, source.revision);
            let mut names = vec!["config.json", "model.safetensors"];
            if has_tokenizer {
                for name in [
                    "tokenizer.json",
                    "tokenizer_config.json",
                    "chat_template.jinja",
                ] {
                    names.push(name);
                    app = app.route(
                        &format!("{base}/{name}"),
                        axum::routing::get(|| async { "{}" }),
                    );
                }
            }
            let siblings: Vec<_> = names
                .into_iter()
                .map(|n| serde_json::json!({"rfilename":n}))
                .collect();
            let flag = flag.clone();
            let revision = source.revision.clone();
            app = app
                .route(
                    &format!("/api/models/{}/revision/{}", source.id, source.revision),
                    axum::routing::get(move || async move {
                        axum::Json(serde_json::json!({"siblings":siblings}))
                    }),
                )
                .route(
                    &format!("{base}/config.json"),
                    axum::routing::get(move || async move { axum::Json(config) }),
                )
                .route(
                    &format!("{base}/model.safetensors"),
                    axum::routing::get(move || async move {
                        if !has_tokenizer && flag.load(Ordering::SeqCst) {
                            StatusCode::SERVICE_UNAVAILABLE.into_response()
                        } else {
                            "weights".into_response()
                        }
                    })
                    .head(move || async move { weight_headers(&revision, b"weights") }),
                );
        }
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let origin = format!("http://{}", listener.local_addr().unwrap());
        let server = tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
        let client = reqwest::Client::builder().no_proxy().build().unwrap();
        let phase = watch::channel(Phase::Downloading(None)).0;
        let log = home.path().join("test.log");
        let acquire =
            || acquire_with_client(&recipe, home.path(), &log, &client, &origin, None, &phase);
        assert!(acquire().await.is_err());
        assert!(main_path.join("complete.json").is_file());
        assert!(!draft_path.join("complete.json").exists());
        // The direct MLX recipe can use the target even while the draft is unavailable.
        let mlx = Recipe::load(home.path(), &"qwen4-mlx".parse().unwrap()).unwrap();
        let target = acquire_with_client(&mlx, home.path(), &log, &client, &origin, None, &phase)
            .await
            .unwrap();
        assert!(target.cached && target.draft.is_none());
        assert_eq!(target.path, main_path);
        drop(target);
        fail.store(false, Ordering::SeqCst);
        let first = acquire().await.unwrap();
        assert!(!first.cached);
        assert_eq!(first.path, main_path);
        assert_eq!(first.draft.as_ref(), Some(&draft_path));
        assert!(!draft_path.join("tokenizer.json").exists());
        server.abort();
        assert!(acquire().await.unwrap().cached);

        // Cached drafts receive the same checks as new downloads.
        let path = draft_path.join("config.json");
        let bad = fs::read_to_string(&path)
            .unwrap()
            .replace("DFlash2", "Invalid");
        fs::write(path, bad).unwrap();
        let error = acquire().await.err().unwrap();
        assert!(format!("{error:#}").contains("DFlash2"));
    }
}
