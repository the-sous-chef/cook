//! The resolver gets the inference host profile. Model downloads and runtime
//! installation continue using separate clients and credentials.
mod cache;
mod hardware;
pub(crate) use cache::still_selected;
use std::{path::Path, time::Duration};

use anyhow::{Context, Result, bail, ensure};
use reqwest::{Client, StatusCode, Url, redirect::Policy};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::recipe::{ModelName, Recipe, RecipeInput, Selection, UpTarget};
use serde_json::{Value, json};

#[derive(clap::Args)]
pub(crate) struct Registry {
    /// Fetch this recipe from a custom base URL. Requires --insecure
    #[arg(long, requires = "insecure", value_name = "BASE")]
    url: Option<String>,
    /// Acknowledge that a custom recipe source can be unsafe. TLS checks stay on
    #[arg(long, requires = "url")]
    insecure: bool,
}

// Leave room for the rest of the controller message, including the Hub token.
const MAX_BUNDLE: usize = 16 * 1024;

#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Bundle {
    model: ModelName,
    recipe: ModelName,
    catalog_revision: String,
    version: String,
    cookbook: Cookbook,
}

#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Cookbook {
    model: File,
    engine: File,
}

#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct File {
    toml: String,
    sha256: String,
}

fn endpoint(base: &str) -> Result<Url> {
    let mut url = Url::parse(base).context("Invalid recipe URL")?;
    ensure!(
        matches!(url.scheme(), "http" | "https")
            && url.host().is_some()
            && url.username().is_empty()
            && url.password().is_none()
            && url.query().is_none()
            && url.fragment().is_none(),
        "Expected an HTTP or HTTPS base URL without credentials, query or fragment"
    );
    url.path_segments_mut()
        .expect("HTTP URL has path segments")
        .pop_if_empty()
        .extend(["api", "v1", "resolve"]);
    Ok(url)
}

fn request(selection: &Selection, profile: Value) -> Value {
    // Only the registry knows whether a name denotes a model or a recipe.
    let mut body = json!({
        "model":selection.name(), "hardware":profile,
        "client":{"version":env!("CARGO_PKG_VERSION"),"engines":crate::engines::SUPPORTED}
    });
    if let Some(version) = selection.pin() {
        body["version"] = json!(version);
    }
    body
}

pub(crate) struct Resolved {
    pub recipe: Recipe,
    pub bundle: RecipeInput,
    pending: Option<(cache::Cache, Selection)>,
    // The controller commits updates after validating the new snapshots.
    pub update: Option<String>,
}

impl Resolved {
    // First installs and pins are saved after controller success. On updates
    // the controller saves the new selection before retiring old snapshots.
    pub fn installed(&self) -> Result<()> {
        if let (Some((cache, selection)), RecipeInput::Registry(bundle)) =
            (&self.pending, &self.bundle)
        {
            cache.store(selection, bundle)?;
        }
        Ok(())
    }
}

enum Intent {
    Pull,
    Load { quiet: bool },
}

// Keep display metadata out of the controller frame and the verified cache.
#[derive(Deserialize)]
struct Reply {
    #[serde(flatten)]
    bundle: Box<Bundle>,
    selection: Option<Explanation>,
    #[serde(default)]
    warnings: Vec<String>,
    #[serde(rename = "engine")]
    _engine: Option<String>,
    engine_version: Option<String>,
    #[serde(rename = "source")]
    _source: Option<String>,
    #[serde(rename = "download_bytes")]
    _download_bytes: Option<u64>,
    #[serde(rename = "quantization")]
    _quantization: Option<String>,
    #[serde(rename = "context_length")]
    _context_length: Option<u32>,
}

#[derive(Deserialize)]
struct Explanation {
    reason: String,
}

fn printable(value: &str) -> String {
    value
        .chars()
        .filter(|c| !c.is_control())
        .take(512)
        .collect()
}

impl Registry {
    pub async fn resolve_up(
        &self,
        home: &Path,
        target: &UpTarget,
        quiet: bool,
    ) -> Result<Resolved> {
        match target {
            UpTarget::Named(selection) => {
                self.resolve(home, selection, Intent::Load { quiet }).await
            }
            UpTarget::File(path) => {
                ensure!(
                    self.url.is_none(),
                    "A local cookbook cannot be used with --url"
                );
                let (name, input) = RecipeInput::read(path)?;
                let recipe = input.resolve(&name)?;
                Ok(Resolved {
                    recipe,
                    bundle: input,
                    pending: None,
                    update: None,
                })
            }
        }
    }

    fn destination(&self) -> Result<Url> {
        if let Some(base) = &self.url {
            ensure!(self.insecure, "A custom recipe URL requires --insecure");
            let url = endpoint(base)?;
            eprintln!(
                "Warning: you are trusting a custom recipe source at {url}. It can change which weights and runtimes Cook uses."
            );
            return Ok(url);
        }
        endpoint("https://cookup.sh")
    }

    pub async fn resolve_pull(&self, home: &Path, selection: &Selection) -> Result<Resolved> {
        self.resolve(home, selection, Intent::Pull).await
    }

    async fn resolve(
        &self,
        home: &Path,
        selection: &Selection,
        intent: Intent,
    ) -> Result<Resolved> {
        let url = self.destination()?;
        let cache = cache::Cache::open(home, &url)?;
        let saved = cache.lookup(selection);
        let mut profile = hardware::profile(home).await;
        let verified = saved
            .as_ref()
            .ok()
            .and_then(|b| b.as_deref())
            .and_then(|bundle| selection.load(bundle).ok());
        if let Some(recipe) = &verified
            && crate::artifacts::cached(recipe, home)
        {
            profile["cached_versions"] = json!([recipe.version]);
        }
        // A missing shard needs repair, not a cookbook upgrade. Conversely,
        // a removed model may still share all its weights with another name.
        let installed = if selection.pin().is_none()
            && verified.is_some()
            && crate::history::History::load(home)?.contains(selection.name())
        {
            verified
        } else {
            None
        };
        let check_updates = matches!(intent, Intent::Load { .. }) && installed.is_some();
        let body = request(selection, profile);
        let lookup = fetch(&url, &body);
        // Don't make an installed model wait for a stalled registry. Explicit
        // refusals and invalid responses still fail the normal lookup.
        let reply = if check_updates {
            tokio::time::timeout(Duration::from_secs(1), lookup)
                .await
                .unwrap_or(Ok(None))
        } else {
            lookup.await
        }?;
        let mut pending = None;
        let mut update = None;
        let (recipe, bundle, explanation, warnings) = if let Some(reply) = reply {
            let offered = selection.load(&reply.bundle)?;
            if let Some(version) = &reply.engine_version {
                ensure!(
                    version == offered.engine.version(),
                    "Registry engine version disagrees with the cookbook"
                );
            }
            let changed =
                installed.filter(|old| old.version != offered.version || old.id != offered.id);
            if changed.is_some() && matches!(intent, Intent::Pull) {
                update = Some(cache.source.clone());
            }
            if let Some(current) = changed
                && check_updates
            {
                let hint = if self.url.is_some() {
                    " with the same --url and --insecure flags"
                } else {
                    ""
                };
                eprintln!(
                    "{} Run 'cook pull {}'{hint} to get the latest changes.",
                    describe_update(&current, &offered),
                    current.name
                );
                let bundle = saved?.context("Installed cookbook disappeared")?;
                (current, bundle, None, Vec::new())
            } else {
                if !check_updates && update.is_none() {
                    pending = Some((cache, selection.clone()));
                }
                (offered, reply.bundle, reply.selection, reply.warnings)
            }
        } else {
            let bundle =
                saved?.context("Recipe registry unavailable and no matching recipe cached")?;
            let reason = "Registry unavailable. Using verified cached recipe".into();
            (
                selection.load(&bundle)?,
                bundle,
                Some(Explanation { reason }),
                Vec::new(),
            )
        };
        recipe.check_platform()?;
        #[cfg(target_os = "linux")]
        if recipe.requirements.requires_ssd {
            ensure!(
                matches!(
                    hardware::medium(&hardware::volume(home)),
                    Some("ssd" | "nvme")
                ),
                "Recipe requires a verified SSD model volume"
            );
        }
        if let Some(explanation) = explanation {
            eprintln!(
                "Selected {}@{} · {}",
                recipe.id,
                &recipe.version[7..19],
                printable(&explanation.reason)
            );
        }
        if !matches!(intent, Intent::Load { quiet: true }) {
            if let Some(warning) = recipe
                .requirements
                .ram_warning(crate::requirements::physical_memory())
            {
                eprintln!("Warning for {}. {warning}", recipe.name);
            }
            for warning in warnings {
                // The local RAM estimate is current and already formatted in GiB.
                if !warning.starts_with("Estimated RAM ") {
                    eprintln!("Warning: {}", printable(&warning));
                }
            }
        }
        Ok(Resolved {
            recipe,
            bundle: RecipeInput::Registry(bundle),
            pending,
            update,
        })
    }
}

fn describe_update(current: &Recipe, new: &Recipe) -> String {
    let name = &current.name;
    let old_engine = current.engine.name();
    let new_engine = new.engine.name();
    if old_engine != new_engine {
        return format!("The default engine for {name} changed from {old_engine} to {new_engine}.");
    }
    if current.engine.version() != new.engine.version() {
        return format!(
            "A new cookbook version for {name} updates {new_engine} from {} to {}.",
            current.engine.version(),
            new.engine.version()
        );
    }
    if current.engine.project().cache_key() != new.engine.project().cache_key() {
        return format!("A new cookbook version for {name} updates the {new_engine} runtime.");
    }
    if let (Some(old), Some(new)) = (
        &current.model.metadata.quantization,
        &new.model.metadata.quantization,
    ) && old != new
    {
        return format!(
            "The default quantization for {name} changed from {} to {}.",
            printable(old),
            printable(new)
        );
    }
    if current.id != new.id {
        return format!(
            "The default recipe for {name} changed from {} to {}.",
            current.id, new.id
        );
    }
    if current.model.source != new.model.source || current.draft != new.draft {
        return format!("A new cookbook version for {name} updates the model weights.");
    }
    if let (Some(old), Some(new)) = (current.engine.context_length(), new.engine.context_length())
        && old != new
    {
        return format!(
            "A new cookbook version for {name} changes the context window from {old} to {new} tokens."
        );
    }
    format!("A new cookbook version is available for {name}.")
}

// Only an unavailable service permits offline reuse. Never hide a refusal,
// an ambiguous pin, a redirect or a malformed response behind a cache hit.
async fn fetch(url: &Url, body: &Value) -> Result<Option<Reply>> {
    // A dedicated client never receives model-host credentials. Refuse
    // redirects so the acknowledgement only applies to the given source.
    let result = Client::builder()
        .redirect(Policy::none())
        .timeout(Duration::from_secs(15))
        .build()?
        .post(url.clone())
        .json(body)
        .send()
        .await;
    let mut response = match result {
        Ok(response) => response,
        Err(error) if error.is_connect() || error.is_timeout() => return Ok(None),
        Err(error) => return Err(error.into()),
    };
    let status = response.status();
    if status == StatusCode::SERVICE_UNAVAILABLE {
        return Ok(None);
    }
    let mut bytes = Vec::new();
    while let Some(chunk) = response.chunk().await? {
        ensure!(
            bytes.len() + chunk.len() <= MAX_BUNDLE,
            "Recipe response exceeds {MAX_BUNDLE} bytes"
        );
        bytes.extend_from_slice(&chunk);
    }
    if status == StatusCode::UNPROCESSABLE_ENTITY
        && let Ok(failure) = serde_json::from_slice::<Explanation>(&bytes)
    {
        bail!("No compatible recipe. {}", printable(&failure.reason));
    }
    ensure!(
        status == StatusCode::OK,
        "Cannot fetch recipe. Server returned {status}"
    );
    serde_json::from_slice(&bytes)
        .map(Some)
        .context("Invalid recipe response")
}

impl Bundle {
    // Re-read the endpoint's actual installed pair. An explicit pin or a
    // local file may have been the last entry in models.json for this name.
    pub fn install_update(
        &self,
        home: &Path,
        source: String,
        name: &ModelName,
    ) -> Result<Option<Recipe>> {
        let cache = cache::Cache::from_source(home, source)?;
        let selection: Selection = name.as_str().parse().map_err(anyhow::Error::msg)?;
        let previous = cache
            .lookup(&selection)?
            .map(|pair| selection.load(&pair))
            .transpose()?;
        cache.store(&selection, self)?;
        Ok(previous)
    }

    pub fn resolve(&self, name: &ModelName) -> Result<Recipe> {
        let group = self.model.as_str();
        ensure!(
            (name == &self.model || name == &self.recipe)
                && crate::recipe::in_group(group, self.recipe.as_str()),
            "Unexpected recipe ID for {name}"
        );
        ensure!(
            self.catalog_revision.len() == 40
                && self.catalog_revision.bytes().all(|b| b.is_ascii_hexdigit()),
            "Invalid catalog commit"
        );
        for (kind, file) in [
            ("model", &self.cookbook.model),
            ("engine", &self.cookbook.engine),
        ] {
            ensure!(
                format!("{:x}", Sha256::digest(file.toml.as_bytes())) == file.sha256,
                "Incorrect {kind} TOML hash"
            );
        }
        let recipe = Recipe::from_registry(
            name,
            self.model.as_str(),
            self.recipe.as_str(),
            &self.cookbook.model.toml,
            &self.cookbook.engine.toml,
        )?;
        ensure!(
            self.version == recipe.version,
            "Incorrect recipe version for {name}"
        );
        Ok(recipe)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use clap::Parser;

    #[test]
    fn pull_and_up_use_cookup_by_default() {
        let destination = |args: &[&str]| {
            let cli = crate::Cli::try_parse_from(args).unwrap();
            match cli.command {
                crate::Action::Pull { registry, .. } | crate::Action::Up { registry, .. } => {
                    registry.destination().unwrap()
                }
                _ => unreachable!(),
            }
        };
        for verb in ["pull", "up"] {
            for model in [
                "qwen4",
                "qwen4-mlx@abcdef012345",
                "lfm3",
                "qwen4-litert-q2",
                "qwen4-litert-q3",
                "new-family-small",
            ] {
                assert_eq!(
                    destination(&["cook", verb, model]).as_str(),
                    "https://cookup.sh/api/v1/resolve"
                );
            }
            assert!(crate::Cli::try_parse_from(["cook", verb, "qwen4", "--local"]).is_err());
        }
    }

    #[test]
    fn sends_the_requested_name_and_pin_without_guessing_the_group() {
        let automatic = request(&"qwen4".parse().unwrap(), json!({}));
        assert_eq!(automatic["model"], "qwen4");
        assert!(automatic.get("recipe").is_none() && automatic.get("version").is_none());
        let exact = request(&"qwen4-mlx@sha256:abcdef012345".parse().unwrap(), json!({}));
        assert_eq!(exact["model"], "qwen4-mlx");
        assert!(exact.get("recipe").is_none());
        assert_eq!(exact["version"], "abcdef012345");
    }

    #[test]
    fn only_model_requests_can_change_variants() {
        let child = include_str!("../cookbooks/models/qwen4/qwen4-mlx.toml");
        let parent = include_str!("../cookbooks/engines/mlx-vlm.toml");
        let file = |toml: &str| json!({"sha256":format!("{:x}",Sha256::digest(toml)),"toml":toml});
        let digest = Sha256::new()
            .chain_update(Sha256::digest(child))
            .chain_update(Sha256::digest(parent))
            .finalize();
        let bundle: Bundle = serde_json::from_value(json!({
            "model":"qwen4","recipe":"qwen4-mlx","version":format!("sha256:{digest:x}"),
            "catalog_revision":"f".repeat(40),
            "cookbook":{"model":file(child),"engine":file(parent)}
        }))
        .unwrap();
        let recipe = bundle.resolve(&"qwen4".parse().unwrap()).unwrap();
        assert_eq!(recipe.engine.name(), "mlx-vlm");
        assert_eq!(recipe.name.as_str(), "qwen4");
        assert!(bundle.resolve(&"qwen4-splash".parse().unwrap()).is_err());
        assert!(bundle.resolve(&"lfm3".parse().unwrap()).is_err());
    }

    #[test]
    fn override_requires_explicit_acknowledgement_on_each_command() {
        for verb in ["pull", "up"] {
            let url = "http://127.0.0.1:8000";
            assert!(crate::Cli::try_parse_from(["cook", verb, "lfm3"]).is_ok());
            assert!(crate::Cli::try_parse_from(["cook", verb, "lfm3", "--url", url]).is_err());
            assert!(crate::Cli::try_parse_from(["cook", verb, "lfm3", "--insecure"]).is_err());
            assert!(
                crate::Cli::try_parse_from(["cook", verb, "lfm3", "--url", url, "--insecure"])
                    .is_ok()
            );
        }
    }

    #[test]
    fn bases_preserve_prefixes_and_reject_credentials_or_ambiguous_destinations() {
        for base in ["https://example.org/review", "https://example.org/review/"] {
            assert_eq!(
                endpoint(base).unwrap().as_str(),
                "https://example.org/review/api/v1/resolve"
            );
        }
        for base in [
            "file:///tmp",
            "ftp://example.org",
            "https://user:secret@example.org",
            "https://example.org/?token=x",
            "http://localhost/#fragment",
        ] {
            assert!(endpoint(base).is_err(), "{base}");
        }
    }
}
