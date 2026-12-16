//! Check shared model metadata and ask the selected engine to verify the architecture.

use std::{fs, io::Read, path::Path};

use anyhow::{Context, Result, bail, ensure};
use serde_json::Value;

use crate::{engines::Engine, recipe::Role};

const MAX_METADATA: usize = 1024 * 1024;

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

pub(crate) fn model(snapshot: &Path, engine: &dyn Engine, role: Role) -> Result<()> {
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
        if filename == "config.json" {
            engine.check_model(role, &metadata)?;
        }
    }
    Ok(())
}

fn validate_metadata(filename: &str, metadata: &Value) -> Result<()> {
    ensure!(metadata.is_object(), "Model metadata must be a JSON object");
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
        let baseline = serde_json::json!({});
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
}
