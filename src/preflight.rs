//! Inspect installed package metadata and model JSON without running Python.

use std::{
    env, fs,
    io::Read,
    path::{Path, PathBuf},
};

use anyhow::{Context, Result, bail, ensure};
use serde_json::Value;

use crate::recipe::Recipe;

const MAX_METADATA: usize = 1024 * 1024;

pub(crate) fn runtime(recipe: &Recipe, runtime: &Path) -> Result<()> {
    let site = runtime.join(format!(
        ".venv/lib/python{}/site-packages",
        recipe.runtime.python
    ));
    let mut vllm = 0;
    let mut metal = 0;
    let mut platform = 0;
    let mut metadata = 0;
    for entry in fs::read_dir(&site).context("Cannot inspect Python runtime metadata")? {
        let path = entry?.path();
        if !path
            .file_name()
            .is_some_and(|name| name.to_string_lossy().ends_with(".dist-info"))
        {
            continue;
        }
        let manifest = read_text(&path.join("METADATA"))?;
        let name = field(&manifest, "Name")
            .context("Package has no Name")?
            .to_ascii_lowercase()
            .replace('_', "-");
        let version = field(&manifest, "Version").context("Package has no Version")?;
        match name.as_str() {
            "vllm" => {
                ensure!(
                    version == format!("{}+cpu", recipe.runtime.vllm.version),
                    "Unexpected vLLM engine installation"
                );
                vllm += 1;
            }
            "vllm-metal" => {
                ensure!(
                    version == recipe.runtime.metal.version,
                    "Unexpected vLLM Metal installation"
                );
                metal += 1;
            }
            _ => {}
        }
        let entries = match read_text(&path.join("entry_points.txt")) {
            Ok(text) => text,
            Err(error)
                if error
                    .downcast_ref::<std::io::Error>()
                    .is_some_and(|error| error.kind() == std::io::ErrorKind::NotFound) =>
            {
                continue;
            }
            Err(error) => return Err(error),
        };
        let mut group = "";
        for line in entries.lines().map(str::trim) {
            if line.starts_with('[') && line.ends_with(']') {
                group = &line[1..line.len() - 1];
            } else if let Some((key, value)) = line.split_once('=') {
                let expected = match (group, key.trim()) {
                    ("vllm.platform_plugins", "metal") => {
                        Some((&mut platform, "vllm_metal:register"))
                    }
                    ("vllm.general_plugins", "metal_model_metadata") => {
                        Some((&mut metadata, "vllm_metal.compat:register_model_compat"))
                    }
                    _ => None,
                };
                if let Some((count, expected)) = expected {
                    ensure!(
                        name == "vllm-metal" && value.trim() == expected,
                        "Unexpected vLLM plugin registration"
                    );
                    *count += 1;
                }
            }
        }
    }
    ensure!(
        vllm == 1 && metal == 1,
        "Required vLLM packages are missing or duplicated"
    );
    ensure!(
        platform == 1 && metadata == 1,
        "Required vLLM plugins are missing or duplicated"
    );
    Ok(())
}

fn field<'a>(metadata: &'a str, name: &str) -> Option<&'a str> {
    metadata
        .lines()
        .take_while(|line| !line.is_empty())
        .filter_map(|line| line.split_once(':'))
        .find_map(|(key, value)| (key == name).then_some(value.trim()))
}

pub(crate) fn read_text(path: &Path) -> Result<String> {
    let mut text = String::new();
    fs::File::open(path)?
        .take(MAX_METADATA as u64 + 1)
        .read_to_string(&mut text)?;
    ensure!(
        text.len() <= MAX_METADATA,
        "Metadata is too large: {}",
        path.display()
    );
    Ok(text)
}

pub(crate) fn hub_cache() -> Result<PathBuf> {
    if let Some(path) = env::var_os("HF_HUB_CACHE") {
        return Ok(path.into());
    }
    let home = match env::var_os("HF_HOME") {
        Some(path) => PathBuf::from(path),
        None => PathBuf::from(env::var_os("HOME").context("HOME is not set")?)
            .join(".cache/huggingface"),
    };
    Ok(home.join("hub"))
}

pub(crate) fn model(snapshot: &Path) -> Result<()> {
    for filename in [
        "config.json",
        "tokenizer_config.json",
        "generation_config.json",
        "model.safetensors.index.json",
    ] {
        let text = match read_text(&snapshot.join(filename)) {
            Ok(text) => text,
            Err(error)
                if error
                    .downcast_ref::<std::io::Error>()
                    .is_some_and(|error| error.kind() == std::io::ErrorKind::NotFound) =>
            {
                if filename == "config.json" {
                    return Err(error).context("Model config is missing");
                }
                continue;
            }
            Err(error) => return Err(error),
        };
        let metadata: Value = serde_json::from_str(&text).context("Invalid model metadata JSON")?;
        validate_metadata(filename, &metadata)?;
    }
    Ok(())
}

fn validate_metadata(filename: &str, metadata: &Value) -> Result<()> {
    ensure!(metadata.is_object(), "Model metadata must be a JSON object");
    if filename == "config.json" {
        ensure!(
            metadata["model_type"] == "lfm3"
                && metadata["architectures"] == serde_json::json!(["Lfm3ForCausalLM"]),
            "This recipe requires the built-in LFM3 text architecture"
        );
    }
    reject_custom_code(metadata)?;
    if filename == "model.safetensors.index.json" {
        let weights = metadata
            .get("weight_map")
            .and_then(Value::as_object)
            .context("Invalid weight map")?;
        for file in weights.values() {
            let file = file.as_str().context("Invalid weight shard name")?;
            ensure!(
                !file.contains(['/', '\\'])
                    && !file.starts_with('.')
                    && file.ends_with(".safetensors"),
                "Weight shards must be safetensors files within the checkpoint"
            );
        }
    }
    Ok(())
}

fn reject_custom_code(value: &Value) -> Result<()> {
    match value {
        Value::Object(object) => {
            for (key, child) in object {
                if matches!(
                    key.as_str(),
                    "model_file" | "speculators_config" | "speculators_model_type"
                ) {
                    bail!("Checkpoint Python imports and model redirects are forbidden: {key}");
                }
                reject_custom_code(child)?;
            }
        }
        Value::Array(array) => {
            for child in array {
                reject_custom_code(child)?;
            }
        }
        _ => {}
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn model_metadata_rejects_code_redirects_and_escaping_shards() {
        let baseline =
            serde_json::json!({"model_type":"lfm3", "architectures":["Lfm3ForCausalLM"]});
        validate_metadata("config.json", &baseline).unwrap();
        for key in ["model_file", "speculators_config", "speculators_model_type"] {
            let mut metadata = baseline.clone();
            metadata["nested"] = serde_json::json!({key:"untrusted"});
            assert!(validate_metadata("config.json", &metadata).is_err());
        }
        for file in [
            "../../outside.safetensors",
            "../outside.safetensors",
            "..\\outside.safetensors",
            "model.bin",
        ] {
            assert!(
                validate_metadata(
                    "model.safetensors.index.json",
                    &serde_json::json!({"weight_map":{"weight":file}})
                )
                .is_err()
            );
        }
    }

    #[test]
    fn installed_packages_and_plugin_registrations_are_checked() {
        let home = tempfile::tempdir().unwrap();
        let recipe = Recipe::load(home.path(), &crate::ModelName::lfm3()).unwrap();
        let site = home.path().join(".venv/lib/python3.12/site-packages");
        for (name, version) in [("vllm", "0.34.0+cpu"), ("vllm-metal", "0.34.0")] {
            let dist = site.join(format!("{name}.dist-info"));
            fs::create_dir_all(&dist).unwrap();
            fs::write(
                dist.join("METADATA"),
                format!("Name: {name}\nVersion: {version}\n"),
            )
            .unwrap();
        }
        let entries = site.join("vllm-metal.dist-info/entry_points.txt");
        fs::write(&entries, "[vllm.platform_plugins]\nmetal = vllm_metal:register\n[vllm.general_plugins]\nmetal_model_metadata = vllm_metal.compat:register_model_compat\n").unwrap();
        runtime(&recipe, home.path()).unwrap();
        fs::write(
            site.join("vllm.dist-info/METADATA"),
            "Name: vllm\nVersion: 0.1.0\n",
        )
        .unwrap();
        assert!(runtime(&recipe, home.path()).is_err());
        fs::write(
            site.join("vllm.dist-info/METADATA"),
            "Name: vllm\nVersion: 0.34.0+cpu\n",
        )
        .unwrap();
        fs::write(
            &entries,
            "[vllm.platform_plugins]\nmetal = untrusted:register\n",
        )
        .unwrap();
        assert!(runtime(&recipe, home.path()).is_err());
        fs::remove_file(&entries).unwrap();
        assert!(runtime(&recipe, home.path()).is_err());
    }
}
