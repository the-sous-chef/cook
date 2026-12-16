//! Only reviewed, built-in engines may turn recipe data into a command.
mod vllm_metal;

use std::{path::Path, time::Duration};

use anyhow::{Result, bail};
use serde_json::Value;
use tokio::process::Command;

use crate::{ModelName, recipe, uv};

pub(crate) fn reserved_name(name: &str) -> bool {
    name == vllm_metal::NAME
}

pub(crate) fn resolve(
    home: &Path,
    extends: &str,
    runtime: toml::Table,
    server: toml::Table,
) -> Result<Box<dyn Engine>> {
    match extends {
        vllm_metal::FILE => {
            let parent = recipe::local_override(home, "cookbooks/engines", vllm_metal::FILE)?;
            Ok(Box::new(vllm_metal::VllmMetal::resolve(
                parent, runtime, server,
            )?))
        }
        _ => bail!(
            "Unsupported engine definition. Expected {}",
            vllm_metal::FILE
        ),
    }
}

pub(crate) struct Launch<'a> {
    pub model: &'a ModelName,
    pub runtime: &'a uv::Environment,
    pub snapshot: &'a Path,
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
    fn check_platform(&self) -> Result<()>;
    fn project(&self) -> &uv::Project;
    fn check_runtime(&self, directory: &Path) -> Result<()>;
    fn check_model(&self, config: &Value) -> Result<()>;
    fn command(&self, launch: Launch<'_>) -> Result<Command>;
    fn startup_stage(&self, output: &str) -> Option<Stage>;
    fn set_thinking(&self, request: &mut Value, enabled: bool);
}
