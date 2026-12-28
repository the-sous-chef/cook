//! The resolver gets the inference host profile. Model downloads and runtime
//! installation continue using separate clients and credentials.
mod hardware;
use std::{path::Path, time::Duration};

use anyhow::{Context, Result, ensure};
use reqwest::{Client, StatusCode, Url, redirect::Policy};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::recipe::{ModelName, Recipe, Selection};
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
    let name = selection.name().as_str();
    let (model, recipe) = match name {
        id if id.starts_with("qwen4-") => ("qwen4", Some(id)),
        _ => (name, None),
    };
    let mut body = json!({
        "model":model, "hardware":profile,
        "client":{"version":env!("CARGO_PKG_VERSION"),"engines":crate::engines::SUPPORTED}
    });
    if let Some(id) = recipe {
        body["recipe"] = json!(id);
    }
    if let Some(version) = selection.pin() {
        body["version"] = json!(version);
    }
    body
}

impl Registry {
    pub async fn fetch(&self, home: &Path, selection: &Selection) -> Result<Option<Box<Bundle>>> {
        let Some(base) = &self.url else {
            return Ok(None);
        };
        ensure!(self.insecure, "A custom recipe URL requires --insecure");
        let url = endpoint(base)?;
        eprintln!(
            "Warning: you are trusting a custom recipe source at {url}. It can change which weights and runtimes Cook uses."
        );
        // A dedicated client never receives model-host credentials. Refuse
        // redirects so the acknowledgement only applies to the given source.
        let mut response = Client::builder()
            .redirect(Policy::none())
            .timeout(Duration::from_secs(15))
            .build()?
            .post(url)
            .json(&request(selection, hardware::profile(home).await))
            .send()
            .await
            .context("Cannot fetch custom recipe")?;
        ensure!(
            response.status() == StatusCode::OK,
            "Cannot fetch custom recipe. Server returned {}",
            response.status()
        );
        let mut bytes = Vec::new();
        while let Some(chunk) = response.chunk().await? {
            ensure!(
                bytes.len() + chunk.len() <= MAX_BUNDLE,
                "Recipe response exceeds {MAX_BUNDLE} bytes"
            );
            bytes.extend_from_slice(&chunk);
        }
        let bundle = serde_json::from_slice(&bytes).context("Invalid recipe response")?;
        Ok(Some(bundle))
    }
}

impl Bundle {
    pub fn resolve(&self, name: &ModelName) -> Result<Recipe> {
        ensure!(
            self.recipe.as_str() == name.default_recipe(),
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
    fn sends_model_before_alias_expansion_and_preserves_explicit_recipe_and_pin() {
        let automatic = request(&"qwen4".parse().unwrap(), json!({}));
        assert_eq!(automatic["model"], "qwen4");
        assert!(automatic.get("recipe").is_none() && automatic.get("version").is_none());
        let exact = request(&"qwen4-mlx@sha256:abcdef012345".parse().unwrap(), json!({}));
        assert_eq!(exact["model"], "qwen4");
        assert_eq!(exact["recipe"], "qwen4-mlx");
        assert_eq!(exact["version"], "abcdef012345");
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
