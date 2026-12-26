//! Run MLX-VLM against a Cook snapshot. Only the embedded adapter serves requests.
use std::{path::Path, time::Duration};

use anyhow::{Context, Result, ensure};
use serde::Deserialize;
use serde_json::{Value, json};
use tokio::process::Command;

use super::{Engine, Launch, Stage};
use crate::{artifacts, preflight, recipe::Role, runtime, security, uv};

pub(super) const NAME: &str = "mlx-vlm";
pub(super) const FILE: &str = "mlx-vlm.toml";
pub(super) const ENGINE: &str = include_str!("../../../cookbooks/engines/mlx-vlm.toml");

#[derive(Deserialize)]
#[serde(deny_unknown_fields, rename_all = "kebab-case")]
struct Runtime {
    mlx_vlm: String,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields, rename_all = "kebab-case")]
struct Server {
    max_context: u32,
}

pub(super) struct MlxVlm {
    target: crate::requirements::Target,
    version: String,
    max_context: u32,
    project: uv::Project,
}

impl MlxVlm {
    pub(super) fn resolve(
        parent: Option<String>,
        runtime: toml::Table,
        server: toml::Table,
    ) -> Result<Self> {
        let mut project: toml::Value = toml::from_str(ENGINE)?;
        if let Some(local) = parent {
            ensure!(
                toml::from_str::<toml::Value>(&local)? == project,
                "MLX-VLM engine sources and security settings are protected"
            );
        }
        let runtime: Runtime = runtime
            .try_into()
            .context("Invalid MLX-VLM runtime settings")?;
        let version = project["tool"]["cook"]["version"].as_str().unwrap();
        ensure!(
            runtime.mlx_vlm == version,
            "Unsupported MLX-VLM version. Expected {version}"
        );
        let server: Server = server
            .try_into()
            .context("Invalid MLX-VLM server settings")?;
        ensure!(
            (1..=1048576).contains(&server.max_context),
            "max-context must be between 1 and 1048576"
        );
        let target = crate::requirements::Target::read(&project)?;
        project["tool"].as_table_mut().unwrap().remove("cook");
        Ok(Self {
            target,
            project: uv::Project::new(NAME, &runtime.mlx_vlm, &project)?,
            version: runtime.mlx_vlm,
            max_context: server.max_context,
        })
    }
}

impl Engine for MlxVlm {
    fn name(&self) -> &'static str {
        NAME
    }

    fn context_length(&self) -> Option<u32> {
        Some(self.max_context)
    }

    fn startup_timeout(&self) -> Duration {
        runtime::MAX_STARTUP
    }

    fn target(&self) -> &crate::requirements::Target {
        &self.target
    }

    fn project(&self) -> runtime::Project<'_> {
        runtime::Project::Uv(&self.project)
    }

    fn check_runtime(&self, directory: &Path) -> Result<()> {
        let site = directory.join(".venv/lib/python3.12/site-packages");
        let metadata = site.join(format!("mlx_vlm-{}.dist-info/METADATA", self.version));
        let manifest =
            preflight::read_text(&metadata).context("Missing MLX-VLM package metadata")?;
        let version = format!("Version: {}", self.version);
        ensure!(
            manifest
                .lines()
                .take_while(|line| !line.is_empty())
                .any(|line| line == version)
                && site.join("mlx_vlm/models/qwen4_moe/__init__.py").is_file(),
            "Expected MLX-VLM {} with Qwen4 support",
            self.version
        );
        Ok(())
    }

    fn required_metadata(&self, _role: Role) -> &'static [&'static str] {
        &[
            "config.json",
            "tokenizer.json",
            "tokenizer_config.json",
            "chat_template.jinja",
        ]
    }

    fn check_model(&self, _role: Role, snapshot: &Path) -> Result<()> {
        super::check_qwen4_4bit("MLX-VLM", &preflight::safetensors(snapshot)?)
    }

    fn command(&self, launch: Launch<'_>) -> Result<Command> {
        let hf_home = launch.snapshot.join(artifacts::HF_DIRECTORY);
        security::private_dir(&hf_home)?;
        let mut command = security::command(&launch.runtime.executable);
        command
            .current_dir(&launch.runtime.directory)
            .args(["-I", "-u", "-c", include_str!("server.py")])
            .arg(launch.socket)
            .arg(launch.snapshot)
            .arg(launch.recipe.name.as_str())
            .arg(self.max_context.to_string())
            .env("COOK_ENGINE_KEY", launch.key)
            .env("HF_HOME", hf_home)
            .env("HF_HUB_OFFLINE", "1")
            .env("HF_HUB_DISABLE_TELEMETRY", "1")
            .env("TRANSFORMERS_OFFLINE", "1");
        Ok(command)
    }

    fn memory_failure(&self, output: &str) -> bool {
        output.contains("insufficient memory") || output.contains("out of memory")
    }

    fn startup_stage(&self, output: &str) -> Option<Stage> {
        if output.contains("MLX-VLM ready") {
            Some(Stage::Readiness)
        } else if output.contains("Loading MLX-VLM") {
            Some(Stage::Loading)
        } else {
            None
        }
    }

    fn set_thinking(&self, request: &mut Value, enabled: bool) {
        request["reasoning_effort"] = json!(if enabled { "high" } else { "none" });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        recipe::{Api, ModelName, Recipe},
        runtime::Environment,
    };
    use std::ffi::OsStr;

    const RECIPE: &str = include_str!("../../../cookbooks/models/qwen4/qwen4-mlx.toml");

    #[test]
    fn accepts_only_the_reviewed_runtime_and_a_single_snapshot() -> Result<()> {
        let temp = tempfile::tempdir()?;
        let home = temp.path();
        let models = home.join("cookbooks/models/custom");
        let engines = home.join("cookbooks/engines");
        security::private_dir(&models)?;
        security::private_dir(&engines)?;
        let name = "custom".parse().unwrap();
        let path = models.join("custom.toml");
        for invalid in [
            RECIPE.replace("0.8.6", "latest"),
            RECIPE.replace("32768", "0"),
            RECIPE.replace("32768", "1048577"),
            RECIPE.replace("[runtime]", "[runtime]\nurl = 'https://example.com'"),
            RECIPE.replace("[model]", "[model]\nfile = 'weights.gguf'"),
            format!("{RECIPE}\nhost = '0.0.0.0'"),
            format!(
                "{RECIPE}\n[draft]\nid = 'owner/draft'\nrevision = '{}'",
                "a".repeat(40)
            ),
        ] {
            security::write(&path, &invalid)?;
            assert!(Recipe::load(home, &name).is_err(), "{invalid}");
        }
        security::write(&path, &RECIPE.replace("32768", "8192"))?;
        let custom = Recipe::load(home, &name)?;
        let bundled = Recipe::load(home, &"qwen4-mlx".parse().unwrap())?;
        assert_eq!(custom.engine.context_length(), Some(8192));
        assert_eq!(custom.engine.project(), bundled.engine.project());
        security::write(
            &engines.join(FILE),
            &ENGINE.replace("pypi.org", "example.com"),
        )?;
        assert!(Recipe::load(home, &name).is_err());
        assert!(NAME.parse::<ModelName>().is_err());
        Ok(())
    }

    #[test]
    fn offline_worker_exposes_only_the_recipe_alias_and_chat_api() -> Result<()> {
        let temp = tempfile::tempdir()?;
        let home = temp.path();
        let recipe = Recipe::load(home, &"qwen4-mlx".parse().unwrap())?;
        assert!(recipe.draft.is_none());
        assert_eq!(recipe.engine.name(), NAME);
        assert_eq!(
            recipe.model.metadata.supported_apis,
            Some(vec![Api::ChatCompletions])
        );
        let runtime = Environment {
            directory: home.to_owned(),
            executable: home.join("python"),
        };
        let snapshot = home.join("model path");
        let socket = home.join("engine.sock");
        let command = recipe.engine.command(Launch {
            recipe: &recipe,
            runtime: &runtime,
            snapshot: &snapshot,
            draft: None,
            socket: &socket,
            key: "launch-key",
        })?;
        let command = command.as_std();
        let args = command.get_args().collect::<Vec<_>>();
        assert_eq!(args[0], "-I");
        assert_eq!(
            &args[4..],
            &[
                socket.as_os_str(),
                snapshot.as_os_str(),
                OsStr::new("qwen4-mlx"),
                OsStr::new("32768")
            ]
        );
        assert!(!args.contains(&OsStr::new("launch-key")));
        for (key, value) in [
            ("COOK_ENGINE_KEY", "launch-key"),
            ("HF_HUB_OFFLINE", "1"),
            ("TRANSFORMERS_OFFLINE", "1"),
        ] {
            assert!(
                command
                    .get_envs()
                    .any(|(k, v)| k == key && v == Some(OsStr::new(value)))
            );
        }
        let mut request = json!({});
        for (enabled, effort) in [(true, "high"), (false, "none")] {
            recipe.engine.set_thinking(&mut request, enabled);
            assert_eq!(request["reasoning_effort"], effort);
        }
        Ok(())
    }

    #[test]
    fn preflight_rejects_other_models_and_incomplete_runtimes() -> Result<()> {
        let temp = tempfile::tempdir()?;
        let home = temp.path();
        let recipe = Recipe::load(home, &"qwen4-mlx".parse().unwrap())?;
        let engine = recipe.engine;
        security::write(&home.join("config.json"), r#"{"model_type":"lfm3"}"#)?;
        assert!(engine.check_model(Role::Main, home).is_err());
        assert!(
            engine
                .required_metadata(Role::Main)
                .contains(&"chat_template.jinja")
        );
        let site = home.join(".venv/lib/python3.12/site-packages");
        let manifest = site.join("mlx_vlm-0.8.6.dist-info/METADATA");
        security::private_dir(manifest.parent().unwrap())?;
        security::write(&manifest, "Name: mlx-vlm\nVersion: 0.8.6\n")?;
        assert!(engine.check_runtime(home).is_err());
        let module = site.join("mlx_vlm/models/qwen4_moe/__init__.py");
        security::private_dir(module.parent().unwrap())?;
        security::write(&module, "")?;
        engine.check_runtime(home)?;
        security::write(&manifest, "Name: mlx-vlm\nVersion: 0.8.5\n")?;
        assert!(engine.check_runtime(home).is_err());
        Ok(())
    }
}
