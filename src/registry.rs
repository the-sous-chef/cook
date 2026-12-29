//! The resolver gets the inference host profile. Model downloads and runtime
//! installation continue using separate clients and credentials.
mod cache;
mod hardware;
use std::{path::Path, time::Duration};

use anyhow::{Context, Result, bail, ensure};
use reqwest::{Client, StatusCode, Url, redirect::Policy};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::recipe::{ModelName, Recipe, RecipeInput, Selection, UpTarget};
use serde_json::{Value, json};

#[derive(clap::Args)]
pub(crate) struct Registry {
    /// Use local and bundled recipes instead of querying cookup.sh
    #[arg(long, conflicts_with = "url")]
    local: bool,
    /// Fetch this recipe from a custom base URL. Requires --insecure
    #[arg(long, requires = "insecure", value_name = "BASE")]
    url: Option<String>,
    /// Acknowledge that a custom recipe source can be unsafe. TLS checks stay on
    #[arg(long, requires = "url")]
    insecure: bool,
}

// Leave room for the rest of the controller message, including the Hub token.
const MAX_BUNDLE: usize = 16 * 1024;

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Bundle {
    model: ModelName,
    recipe: ModelName,
    catalog_revision: String,
    version: String,
    cookbook: Cookbook,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Cookbook {
    model: File,
    engine: File,
}

#[derive(Serialize, Deserialize)]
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
    pub pin: Option<String>,
    pub bundle: Option<RecipeInput>,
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
            UpTarget::Named(selection) => self.resolve(home, selection, quiet).await,
            UpTarget::File(path) => {
                ensure!(
                    self.url.is_none(),
                    "A local cookbook cannot be used with --url"
                );
                let (name, input) = RecipeInput::read(path)?;
                let recipe = input.resolve(&name)?;
                Ok(Resolved {
                    pin: Some(recipe.version.clone()),
                    recipe,
                    bundle: Some(input),
                })
            }
        }
    }

    fn destination(&self) -> Result<Option<Url>> {
        if let Some(base) = &self.url {
            ensure!(self.insecure, "A custom recipe URL requires --insecure");
            let url = endpoint(base)?;
            eprintln!(
                "Warning: you are trusting a custom recipe source at {url}. It can change which weights and runtimes Cook uses."
            );
            return Ok(Some(url));
        }
        if self.local {
            return Ok(None);
        }
        Ok(Some(endpoint("https://cookup.sh")?))
    }

    pub async fn resolve(
        &self,
        home: &Path,
        selection: &Selection,
        quiet: bool,
    ) -> Result<Resolved> {
        let Some(url) = self.destination()? else {
            let (recipe, pin) = selection.load(home, None)?;
            return Ok(Resolved {
                recipe,
                pin,
                bundle: None,
            });
        };
        let cache = cache::Cache::open(home, &url)?;
        let saved = cache.lookup(selection);
        let mut profile = hardware::profile(home).await;
        if let Ok(Some(bundle)) = &saved
            && let Ok((recipe, _)) = selection.load(home, Some(bundle))
            && crate::artifacts::cached(&recipe, home)
        {
            profile["cached_versions"] = json!([recipe.version]);
        }
        let (bundle, explanation, warnings, online) =
            match fetch(&url, &request(selection, profile)).await {
                Ok(Some(reply)) => (reply.bundle, reply.selection, reply.warnings, true),
                Ok(None) => {
                    let bundle = saved?
                        .context("Recipe registry unavailable and no matching recipe cached")?;
                    (
                        bundle,
                        Some(Explanation {
                            reason: "Registry unavailable. Using verified cached recipe".into(),
                        }),
                        Vec::new(),
                        false,
                    )
                }
                Err(error) => return Err(error),
            };
        let (recipe, pin) = selection.load(home, Some(&bundle))?;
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
        if online {
            cache.store(selection, &bundle)?;
        }
        if let Some(explanation) = explanation {
            eprintln!(
                "Selected {}@{} · {}",
                recipe.id,
                &recipe.version[7..19],
                printable(&explanation.reason)
            );
        }
        if !quiet {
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
            pin,
            bundle: Some(RecipeInput::Registry(bundle)),
        })
    }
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
                    destination(&["cook", verb, model]).unwrap().as_str(),
                    "https://cookup.sh/api/v1/resolve"
                );
            }
            assert!(destination(&["cook", verb, "qwen4", "--local"]).is_none());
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
            assert!(crate::Cli::try_parse_from(["cook", verb, "lfm3", "--local"]).is_ok());
            assert!(
                crate::Cli::try_parse_from([
                    "cook",
                    verb,
                    "lfm3",
                    "--local",
                    "--url",
                    url,
                    "--insecure"
                ])
                .is_err()
            );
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
