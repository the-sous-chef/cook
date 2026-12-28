//! Keep verified recipe pairs separate from local overrides. Each endpoint
//! has its own namespace, including its scheme, port and path prefix.
use super::{Bundle, Selection, ids};
use crate::security;
use anyhow::{Context, Result, ensure};
use reqwest::Url;
use sha2::{Digest, Sha256};
use std::{
    fs,
    io::Write,
    path::{Path, PathBuf},
};

pub(super) struct Cache(PathBuf);

impl Cache {
    pub fn open(home: &Path, url: &Url, selection: &Selection) -> Result<Self> {
        let mut root = home.to_path_buf();
        let source = format!("{:x}", Sha256::digest(url.as_str()));
        for part in ["recipes", &source, ids(selection.name()).0] {
            root.push(part);
            security::private_dir(&root)?;
        }
        Ok(Self(root))
    }

    fn write(&self, name: &str, data: &[u8]) -> Result<()> {
        let mut file = tempfile::NamedTempFile::new_in(&self.0)?;
        file.write_all(data)?;
        file.persist(self.0.join(name))?;
        Ok(())
    }

    // An exact fetch must never change the offline default.
    pub fn store(&self, selection: &Selection, bundle: &Bundle) -> Result<()> {
        let key = format!("{}~{}", bundle.recipe, &bundle.version[7..]);
        self.write(&format!("{key}.json"), &serde_json::to_vec(bundle)?)?;
        if selection.pin().is_none() {
            self.write(&format!("{}.latest", selection.name()), key.as_bytes())?;
        }
        Ok(())
    }

    pub fn lookup(&self, selection: &Selection) -> Result<Option<Box<Bundle>>> {
        let name = selection.name();
        let (_, exact) = ids(name);
        let latest = if selection.pin().is_none() {
            let Some(key) = security::read(&self.0.join(format!("{name}.latest")))? else {
                return Ok(None);
            };
            Some(key)
        } else {
            None
        };
        let mut found = None;
        for file in fs::read_dir(&self.0)? {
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
                || exact.is_some_and(|id| id != recipe)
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
            bundle.recipe.as_str() == id && bundle.version == format!("sha256:{hex}"),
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
        let cache = Cache::open(home.path(), &url, &model)?;
        cache.store(&model, &bundle)?;
        let other = Cache::open(home.path(), &url.join("b")?, &model)?;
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
        assert!(model.load(home.path(), Some(&saved)).is_err());
        Ok(())
    }
}
