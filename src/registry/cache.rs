//! Keep verified recipe pairs separate from local overrides. Each endpoint
//! has its own namespace, including its scheme, port and path prefix.
use super::{Bundle, Selection};
use crate::{
    recipe::{Recipe, in_group},
    security,
};
use anyhow::{Context, Result, ensure};
use reqwest::Url;
use sha2::{Digest, Sha256};
use std::{
    fs,
    io::Write,
    path::{Path, PathBuf},
};

pub(super) struct Cache {
    root: PathBuf,
    pub source: String,
}

// The catalog has one row per name. Different registries, or a temporary
// pin under that name, can leave other installed defaults in use. Check
// only current selections, never historical recipe JSON files.
pub(crate) fn still_selected<'a>(
    home: &Path,
    names: impl Iterator<Item = &'a str> + Clone,
    uses: impl Fn(&Recipe) -> bool,
) -> Result<bool> {
    let recipes = home.join("recipes");
    if security::open_dir(&recipes)?.is_none() {
        return Ok(false);
    }
    for endpoint in fs::read_dir(recipes)? {
        let endpoint = endpoint?;
        let key = endpoint.file_name().to_string_lossy().into_owned();
        if key.len() != 64 || !key.bytes().all(|b| b.is_ascii_hexdigit()) {
            continue;
        }
        let root = endpoint.path();
        if security::open_dir(&root)?.is_none() {
            continue;
        }
        let cache = Cache { root, source: key };
        for name in names.clone() {
            let Ok(selection) = name.parse::<Selection>() else {
                continue;
            };
            if let Some(pair) = cache.lookup(&selection)?
                && uses(&selection.load(&pair)?)
            {
                return Ok(true);
            }
        }
    }
    Ok(false)
}

impl Cache {
    pub fn open(home: &Path, url: &Url) -> Result<Self> {
        let source = format!("{:x}", Sha256::digest(url.as_str()));
        Self::from_source(home, source)
    }

    pub fn from_source(home: &Path, source: String) -> Result<Self> {
        ensure!(
            source.len() == 64 && source.bytes().all(|c| c.is_ascii_hexdigit()),
            "Invalid registry cache key"
        );
        let mut root = home.to_path_buf();
        for part in ["recipes", &source] {
            root.push(part);
            security::private_dir(&root)?;
        }
        Ok(Self { root, source })
    }

    fn write(group: &Path, name: &str, data: &[u8]) -> Result<()> {
        let mut file = tempfile::NamedTempFile::new_in(group)?;
        file.write_all(data)?;
        file.persist(group.join(name))?;
        Ok(())
    }

    // An exact fetch must never change the offline default.
    pub fn store(&self, selection: &Selection, bundle: &Bundle) -> Result<()> {
        let group = self.root.join(bundle.model.as_str());
        security::private_dir(&group)?;
        let key = format!("{}~{}", bundle.recipe, &bundle.version[7..]);
        Self::write(&group, &format!("{key}.json"), &serde_json::to_vec(bundle)?)?;
        if selection.pin().is_none() {
            Self::write(
                &group,
                &format!("{}.latest", selection.name()),
                key.as_bytes(),
            )?;
        }
        Ok(())
    }

    pub fn lookup(&self, selection: &Selection) -> Result<Option<Box<Bundle>>> {
        // A requested variant can belong to a hyphenated group. Use only
        // directories created from verified replies, and require a unique hit.
        let mut saved = None;
        for entry in fs::read_dir(&self.root)? {
            let entry = entry?;
            let Ok(group) = entry.file_name().into_string() else {
                continue;
            };
            if in_group(&group, selection.name().as_str())
                && security::open_dir(&entry.path())?.is_some()
                && let Some(bundle) = self.lookup_group(&group, selection)?
            {
                ensure!(saved.is_none(), "Ambiguous cached recipe name");
                saved = Some(bundle);
            }
        }
        Ok(saved)
    }

    fn lookup_group(&self, group: &str, selection: &Selection) -> Result<Option<Box<Bundle>>> {
        let name = selection.name().as_str();
        let directory = self.root.join(group);
        let latest = if selection.pin().is_none() {
            let Some(key) = security::read(&directory.join(format!("{name}.latest")))? else {
                return Ok(None);
            };
            Some(key)
        } else {
            None
        };
        let mut found = None;
        for file in fs::read_dir(directory)? {
            let file = file?;
            let Ok(filename) = file.file_name().into_string() else {
                continue;
            };
            let Some(key) = filename.strip_suffix(".json") else {
                continue;
            };
            let Some((recipe, hex)) = key.split_once('~') else {
                continue;
            };
            if latest.as_ref().is_some_and(|v| v != key)
                || (name != group && name != recipe)
                || selection
                    .pin()
                    .is_some_and(|prefix| !hex.starts_with(prefix))
            {
                continue;
            }
            ensure!(
                found.is_none(),
                "Ambiguous cached recipe version. Supply the complete digest"
            );
            found = Some((file.path(), recipe.to_owned(), hex.to_owned()));
        }
        let Some((path, id, hex)) = found else {
            return Ok(None);
        };
        let text = security::read(&path)?.context("Cached recipe disappeared")?;
        let bundle: Box<Bundle> = serde_json::from_str(&text).context("Invalid cached recipe")?;
        ensure!(
            bundle.model.as_str() == group
                && bundle.recipe.as_str() == id
                && bundle.version == format!("sha256:{hex}"),
            "Cached recipe identity mismatch"
        );
        // The caller rechecks content hashes, the complete version, supported
        // engine releases and local hardware for offline and online results.
        Ok(Some(bundle))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    fn fixture() -> Bundle {
        let child = include_str!("../../cookbooks/models/qwen4/qwen4-splash.toml");
        let parent = include_str!("../../cookbooks/engines/splash.toml");
        let file = |toml: &str| json!({"sha256":format!("{:x}",Sha256::digest(toml)),"toml":toml});
        let digest = Sha256::new()
            .chain_update(Sha256::digest(child))
            .chain_update(Sha256::digest(parent))
            .finalize();
        serde_json::from_value(json!({
            "model":"qwen4","recipe":"qwen4-splash","version":format!("sha256:{digest:x}"),
            "catalog_revision":"a".repeat(40),"cookbook":{"model":file(child),"engine":file(parent)}
        }))
        .unwrap()
    }

    #[test]
    fn scopes_by_endpoint_and_checks_ambiguity_identity_and_tampering() -> Result<()> {
        let home = tempfile::tempdir()?;
        let bundle = fixture();
        let model: Selection = "qwen4".parse().unwrap();
        let short = &bundle.version[7..19];
        let pin: Selection = format!("qwen4-splash@{short}").parse().unwrap();
        let url = Url::parse("https://example.org/a")?;
        let cache = Cache::open(home.path(), &url)?;
        cache.store(&model, &bundle)?;
        let other = Cache::open(home.path(), &url.join("b")?)?;
        assert!(other.lookup(&pin)?.is_none());
        assert!(cache.lookup(&"qwen4-mlx".parse().unwrap())?.is_none());
        let saved = cache.lookup(&pin)?.unwrap();
        assert_eq!(saved.resolve(pin.name())?.version, bundle.version);
        let mut changed = fixture();
        changed.version = format!("sha256:{short}{}", "f".repeat(52));
        cache.store(&pin, &changed)?;
        assert!(cache.lookup(&pin).is_err());
        assert_eq!(cache.lookup(&model)?.unwrap().version, bundle.version);
        let mut tampered = fixture();
        tampered.cookbook.engine.toml.push('#');
        cache.store(&model, &tampered)?;
        let saved = cache.lookup(&model)?.unwrap();
        assert!(model.load(&saved).is_err());
        Ok(())
    }
}
