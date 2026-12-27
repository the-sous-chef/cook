//! Only reviewed, built-in engines may turn recipe data into a command.
pub(crate) mod basalt;
pub(crate) mod halogen;
mod litert_lm;
mod llama_cpp;
mod mlx_vlm;
mod splash;
mod vllm_metal;

use std::{path::Path, time::Duration};

use anyhow::{Result, bail, ensure};
use serde_json::Value;
use tokio::process::Command;

use crate::{
    recipe::{Recipe, Role, Source},
    runtime,
};

pub(crate) fn reserved_name(name: &str) -> bool {
    matches!(
        name,
        vllm_metal::NAME
            | splash::NAME
            | llama_cpp::NAME
            | basalt::NAME
            | halogen::NAME
            | mlx_vlm::NAME
            | litert_lm::NAME
    )
}

// Select the reviewed file before opening a local override. Only these
// filenames may be used as paths, even for an untrusted model recipe.
pub(crate) fn definition(extends: &str) -> Result<&'static str> {
    match extends {
        basalt::FILE => Ok(basalt::ENGINE),
        halogen::FILE => Ok(halogen::ENGINE),
        litert_lm::FILE => Ok(litert_lm::ENGINE),
        llama_cpp::FILE => Ok(llama_cpp::ENGINE),
        mlx_vlm::FILE => Ok(mlx_vlm::ENGINE),
        splash::FILE => Ok(splash::ENGINE),
        vllm_metal::FILE => Ok(vllm_metal::ENGINE),
        _ => bail!(
            "Unsupported engine definition. Expected {}, {}, {}, {}, {}, {} or {}",
            basalt::FILE,
            halogen::FILE,
            litert_lm::FILE,
            mlx_vlm::FILE,
            vllm_metal::FILE,
            splash::FILE,
            llama_cpp::FILE
        ),
    }
}

pub(crate) fn resolve(
    parent: Option<String>,
    extends: &str,
    runtime: toml::Table,
    server: toml::Table,
    model: &Source,
    draft: Option<&Source>,
) -> Result<Box<dyn Engine>> {
    if let Some(file) = &model.file {
        ensure!(
            (extends == llama_cpp::FILE && file.ends_with(".gguf"))
                || (extends == litert_lm::FILE && file.ends_with(".litertlm"))
                || (extends == halogen::FILE && model.is_halogen())
                || (extends == basalt::FILE && file.ends_with(".basalt")),
            "model.file requires a .gguf for llama.cpp, a .litertlm for LiteRT-LM, a .hgn for Halogen or a .basalt pack for Basalt"
        );
    }
    match extends {
        basalt::FILE => {
            ensure!(
                draft.is_none(),
                "Basalt packs do not accept a separate draft model"
            );
            Ok(Box::new(basalt::Basalt::resolve(
                parent, runtime, server, model,
            )?))
        }
        halogen::FILE => {
            ensure!(draft.is_none(), "Halogen uses its own draft head");
            Ok(Box::new(halogen::Halogen::resolve(
                parent, runtime, server, model,
            )?))
        }
        litert_lm::FILE => {
            ensure!(draft.is_none(), "LiteRT-LM does not accept a draft model");
            Ok(Box::new(litert_lm::LiteRtLm::resolve(
                parent, runtime, server, model,
            )?))
        }
        llama_cpp::FILE => {
            ensure!(draft.is_none(), "llama.cpp does not accept a draft model");
            Ok(Box::new(llama_cpp::LlamaCpp::resolve(
                parent, runtime, server, model,
            )?))
        }
        mlx_vlm::FILE => {
            ensure!(draft.is_none(), "MLX-VLM does not accept a draft model");
            Ok(Box::new(mlx_vlm::MlxVlm::resolve(parent, runtime, server)?))
        }
        splash::FILE => {
            ensure!(draft.is_some(), "Splash requires a pinned [draft] model");
            Ok(Box::new(splash::Splash::resolve(parent, runtime, server)?))
        }
        vllm_metal::FILE => {
            ensure!(draft.is_none(), "vLLM-Metal does not accept a draft model");
            Ok(Box::new(vllm_metal::VllmMetal::resolve(
                parent, runtime, server,
            )?))
        }
        _ => bail!("Unsupported engine definition"),
    }
}

pub(crate) struct Launch<'a> {
    pub recipe: &'a Recipe,
    pub runtime: &'a runtime::Environment,
    pub snapshot: &'a Path,
    pub draft: Option<&'a Path>,
    pub socket: &'a Path,
    pub key: &'a str,
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug)]
pub(crate) enum Stage {
    Starting(&'static str),
    Loading,
    Cache,
    Warmup,
    Readiness,
}

/// Resolving a recipe is side-effect free. Only loading a model needs an
/// installed runtime and a compatible machine. Pulls still check the model.
pub(crate) trait Engine: Send + Sync {
    fn name(&self) -> &'static str;
    fn context_length(&self) -> Option<u32>;
    fn startup_timeout(&self) -> Duration;
    fn target(&self) -> &crate::requirements::Target;
    fn project(&self) -> runtime::Project<'_>;
    fn check_runtime(&self, directory: &Path) -> Result<()>;
    fn required_metadata(&self, role: Role) -> &'static [&'static str];
    fn check_model(&self, role: Role, snapshot: &Path) -> Result<()>;
    fn readiness_path(&self) -> &'static str {
        "/health"
    }
    fn command(&self, launch: Launch<'_>) -> Result<Command>;
    /// Engine-specific signs of temporary memory pressure in lowercased startup output.
    fn memory_failure(&self, output: &str) -> bool;
    fn startup_stage(&self, output: &str) -> Option<Stage>;
    fn set_thinking(&self, request: &mut Value, enabled: bool);
}

fn check_qwen4_4bit(engine: &str, config: &Value) -> Result<()> {
    let text = &config["text_config"];
    ensure!(
        config["model_type"] == "qwen4_moe"
            && config["architectures"] == serde_json::json!(["Qwen4MoeForConditionalGeneration"])
            && config["quantization"]["bits"] == 4
            && config["quantization"]["mode"] == "affine"
            && text["hidden_size"] == 2048
            && text["num_hidden_layers"] == 40
            && text["vocab_size"] == 248320,
        "{engine} requires the 4-bit MLX Qwen4-35B-A3B model"
    );
    Ok(())
}
