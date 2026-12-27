//! A single local LiteRT-LM package, using the Metal backend on Apple Silicon.
mod package;

use std::{path::Path, time::Duration};

use anyhow::{Context, Result, ensure};
use serde::Deserialize;
use serde_json::{Value, json};
use tokio::process::Command;

use super::{Engine, Launch, Stage};
use crate::{
    preflight,
    recipe::{Role, Source},
    runtime, security, uv,
};

pub(super) const NAME: &str = "litert-lm";
pub(super) const FILE: &str = "litert-lm.toml";
pub(super) const ENGINE: &str = include_str!("../../../cookbooks/engines/litert-lm.toml");
const SERVER: &str = concat!(
    include_str!("../text_chat.py"),
    "\n",
    include_str!("server.py")
);

#[derive(Deserialize)]
#[serde(deny_unknown_fields, rename_all = "kebab-case")]
struct Runtime {
    litert_lm: String,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields, rename_all = "kebab-case")]
struct Server {
    max_context: u32,
}

pub(super) struct LiteRtLm {
    target: crate::requirements::Target,
    project: uv::Project,
    version: String,
    file: String,
    max_context: u32,
}

impl LiteRtLm {
    pub(super) fn resolve(
        parent: Option<String>,
        runtime: toml::Table,
        server: toml::Table,
        model: &Source,
    ) -> Result<Self> {
        let runtime: Runtime = runtime
            .try_into()
            .context("Invalid LiteRT-LM runtime settings")?;
        let (project, target) = uv::Project::reviewed(NAME, ENGINE, parent, &runtime.litert_lm)?;
        let server: Server = server
            .try_into()
            .context("Invalid LiteRT-LM server settings")?;
        ensure!(
            (1..=1048576).contains(&server.max_context),
            "max-context must be between 1 and 1048576"
        );
        Ok(Self {
            target,
            project,
            version: runtime.litert_lm,
            file: model
                .file
                .clone()
                .context("LiteRT-LM requires model.file")?,
            max_context: server.max_context,
        })
    }
}

impl Engine for LiteRtLm {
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
        let metadata = site.join(format!(
            "litert_lm_api_nightly-{}.dist-info/METADATA",
            self.version
        ));
        let manifest =
            preflight::read_text(&metadata).context("Missing LiteRT-LM package metadata")?;
        let version = format!("Version: {}", self.version);
        ensure!(
            manifest
                .lines()
                .take_while(|line| !line.is_empty())
                .any(|line| line == version)
                && site.join("litert_lm/liblitert-lm.dylib").is_file()
                && site.join("litert_lm/__init__.py").is_file(),
            "Expected LiteRT-LM {} with its native library",
            self.version
        );
        Ok(())
    }

    fn required_metadata(&self, _role: Role) -> &'static [&'static str] {
        &[]
    }

    fn check_model(&self, _role: Role, snapshot: &Path) -> Result<()> {
        package::check(&snapshot.join(&self.file))
    }

    fn command(&self, launch: Launch<'_>) -> Result<Command> {
        let mut command = security::command(&launch.runtime.executable);
        command
            .current_dir(&launch.runtime.directory)
            .args(["-I", "-u", "-c", SERVER])
            .arg(launch.socket)
            .arg(launch.snapshot.join(&self.file))
            .arg(launch.recipe.name.as_str())
            .arg(self.max_context.to_string())
            .env("HOME", &launch.runtime.directory)
            .env("COOK_ENGINE_KEY", launch.key);
        Ok(command)
    }

    fn memory_failure(&self, output: &str) -> bool {
        output.contains("out of memory") || output.contains("failed to allocate")
    }

    fn startup_stage(&self, output: &str) -> Option<Stage> {
        if output.contains("LiteRT-LM ready") {
            Some(Stage::Readiness)
        } else if output.contains("Loading LiteRT-LM") {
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
        history::History,
        recipe::{ModelName, Recipe},
        runtime::Environment,
    };
    use std::ffi::OsStr;

    const RECIPE: &str = include_str!("../../../cookbooks/models/qwen4/qwen4-litert-q2.toml");

    #[test]
    fn pins_runtime_and_limits_input_to_one_local_package() -> Result<()> {
        let name = "qwen4-litert-q2".parse().unwrap();
        let resolve = |text: &str, parent: &str| {
            Recipe::from_registry(&name, "qwen4", "qwen4-litert-q2", text, parent)
        };
        resolve(RECIPE, ENGINE)?;
        assert!(NAME.parse::<ModelName>().is_err());
        assert!(resolve(RECIPE, &ENGINE.replace("pypi.org", "example.org")).is_err());
        for invalid in [
            RECIPE.replace("0.22.0.dev20261225", "latest"),
            RECIPE.replace("32768", "0"),
            RECIPE.replace("32768", "1048577"),
            RECIPE.replace("[runtime]", "[runtime]\npython = '3.13'"),
            RECIPE.replace("file = \"qwen4-35b-a3b-q2.litertlm\"", ""),
            format!("{RECIPE}\nhost = '0.0.0.0'"),
            format!(
                "{RECIPE}\n[draft]\nid = 'owner/draft'\nrevision = '{}'",
                "a".repeat(40)
            ),
        ] {
            assert!(resolve(&invalid, ENGINE).is_err(), "{invalid}");
        }
        for file in [
            "../m.litertlm",
            "/m.litertlm",
            "a/b.litertlm",
            "-m.litertlm",
            "m.basalt",
            "m.gguf",
            "m.litertlm?x",
        ] {
            assert!(resolve(&RECIPE.replace("qwen4-35b-a3b-q2.litertlm", file), ENGINE).is_err());
        }
        Ok(())
    }

    #[test]
    fn launches_an_isolated_metal_worker_with_an_environment_key() -> Result<()> {
        let temp = tempfile::tempdir()?;
        let home = temp.path();
        let recipe = Recipe::load(home, &"qwen4-litert-q2".parse().unwrap())?;
        let runtime = Environment {
            directory: home.to_owned(),
            executable: home.join("python"),
        };
        let socket = home.join("e0.sock");
        let snapshot = home.join("model path");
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
        assert_eq!(args[4], socket);
        assert_eq!(args[5], snapshot.join("qwen4-35b-a3b-q2.litertlm"));
        assert_eq!(
            &args[6..],
            &[OsStr::new("qwen4-litert-q2"), OsStr::new("32768")]
        );
        assert!(!args.contains(&OsStr::new("launch-key")));
        assert!(
            command
                .get_envs()
                .any(|(k, v)| k == "COOK_ENGINE_KEY" && v == Some(OsStr::new("launch-key")))
        );
        let mut request = json!({});
        recipe.engine.set_thinking(&mut request, false);
        assert_eq!(request["reasoning_effort"], "none");
        let site = home.join(".venv/lib/python3.12/site-packages");
        let metadata = site.join("litert_lm_api_nightly-0.22.0.dev20261225.dist-info/METADATA");
        security::private_dir(metadata.parent().unwrap())?;
        security::write(&metadata, "Version: 0.22.0.dev20261225\n")?;
        security::private_dir(&site.join("litert_lm"))?;
        security::write(&site.join("litert_lm/__init__.py"), "")?;
        assert!(recipe.engine.check_runtime(home).is_err());
        security::write(&site.join("litert_lm/liblitert-lm.dylib"), "test")?;
        recipe.engine.check_runtime(home)?;
        Ok(())
    }

    #[test]
    fn variants_share_the_runtime_but_keep_separate_packages() -> Result<()> {
        let temp = tempfile::tempdir()?;
        let home = temp.path();
        let q2 = Recipe::load(home, &"qwen4-litert-q2".parse().unwrap())?;
        let q3 = Recipe::load(home, &"qwen4-litert-q3".parse().unwrap())?;
        assert_eq!(q2.engine.project(), q3.engine.project());
        assert_ne!(q2.version, q3.version);
        assert!(!q2.model.source.shares_snapshot(&q3.model.source));
        let history = History::load(home)?;
        for (recipe, quant) in [(&q2, "Q2"), (&q3, "Q3")] {
            let source = &recipe.model.source;
            let file = format!("qwen4-35b-a3b-{}.litertlm", quant.to_lowercase());
            assert_eq!(source.selected_files()?, Some(vec![file.clone()]));
            let snapshot = source.path(home);
            security::private_dir(&snapshot)?;
            let bytes = package::fixture();
            std::fs::write(snapshot.join(&file), &bytes)?;
            recipe.engine.check_model(Role::Main, &snapshot)?;
            let manifest = json!({
                "model": source.id,
                "revision": source.revision,
                "files": [{"name": file, "size": bytes.len()}]
            });
            security::write(&snapshot.join("complete.json"), &manifest.to_string())?;
            history.pulled(recipe, &snapshot)?;
            let entries = serde_json::to_value(history.details([]))?;
            let entry = entries
                .as_array()
                .unwrap()
                .iter()
                .find(|entry| entry["name"] == recipe.name.as_str())
                .unwrap();
            assert_eq!(entry["engine"], NAME);
            assert_eq!(entry["recipe_quantization"], quant);
            assert_eq!(entry["file"], file);
            assert_eq!(entry["context_length"], 32768);
        }
        history.remove(&q2.name, None, [])?;
        assert!(!q2.model.source.path(home).exists());
        assert!(q3.model.source.path(home).exists());
        Ok(())
    }
}
