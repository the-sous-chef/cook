//! Fetch one static recipe for one command. Model weights and runtimes still
//! use their normal providers, credentials and caches.
use std::time::Duration;

use anyhow::{Context, Result, ensure};
use reqwest::{Client, StatusCode, Url, redirect::Policy};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::recipe::{ModelName, Recipe};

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

fn endpoint(base: &str, name: &ModelName) -> Result<Url> {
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
        .push("recipes")
        .push(&format!("{}.json", name.default_recipe()));
    Ok(url)
}

impl Registry {
    pub async fn fetch(&self, name: &ModelName) -> Result<Option<Box<Bundle>>> {
        let Some(base) = &self.url else {
            return Ok(None);
        };
        ensure!(self.insecure, "A custom recipe URL requires --insecure");
        let url = endpoint(base, name)?;
        eprintln!(
            "Warning: you are trusting a custom recipe source at {url}. It can change which weights and runtimes Cook uses."
        );
        // A dedicated client never receives model-host credentials. Refuse
        // redirects so the acknowledgement only applies to the given source.
        let mut response = Client::builder()
            .redirect(Policy::none())
            .timeout(Duration::from_secs(15))
            .build()?
            .get(url)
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
        let name = "qwen4".parse().unwrap();
        for base in ["https://example.org/review", "https://example.org/review/"] {
            assert_eq!(
                endpoint(base, &name).unwrap().as_str(),
                "https://example.org/review/recipes/qwen4-splash.json"
            );
        }
        for base in [
            "file:///tmp",
            "ftp://example.org",
            "https://user:secret@example.org",
            "https://example.org/?token=x",
            "http://localhost/#fragment",
        ] {
            assert!(endpoint(base, &name).is_err(), "{base}");
        }
    }
}
