//! Splash's packaged launcher runs from the verified release, with no system Python.
use std::{path::Path, time::Duration};

use anyhow::{Context, Result, ensure};
use serde::Deserialize;
use serde_json::{Value, json};
use tokio::process::Command;

use super::{Engine, Launch, Stage};
use crate::{native::Release, recipe::Role, runtime, security};

pub(super) const NAME: &str = "splash";
pub(super) const FILE: &str = "splash.toml";
const ENGINE: &str = include_str!("../../cookbooks/engines/splash.toml");

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Runtime {
    splash: String,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields, rename_all = "kebab-case")]
struct Server {
    max_context: u32,
}

pub(super) struct Splash {
    release: Release,
    server: Server,
}

impl Splash {
    pub(super) fn resolve(
        parent: Option<String>,
        runtime: toml::Table,
        server: toml::Table,
    ) -> Result<Self> {
        let bundled: toml::Value = toml::from_str(ENGINE)?;
        if let Some(local) = parent {
            ensure!(
                toml::from_str::<toml::Value>(&local)? == bundled,
                "Splash engine sources and security settings are protected"
            );
        }
        let release: Release = bundled["tool"]["cook"]["release"].clone().try_into()?;
        let runtime: Runtime = runtime
            .try_into()
            .context("Invalid Splash runtime settings")?;
        ensure!(
            runtime.splash == release.version,
            "Unsupported Splash version. Expected {}",
            release.version
        );
        let server: Server = server
            .try_into()
            .context("Invalid Splash server settings")?;
        ensure!(
            (1..=1048576).contains(&server.max_context),
            "max-context must be between 1 and 1048576"
        );
        Ok(Self { release, server })
    }
}

fn supported_chip(brand: &str) -> bool {
    brand
        .strip_prefix("Apple M")
        .and_then(|rest| rest.split_whitespace().next())
        .and_then(|major| major.parse::<u32>().ok())
        .is_some_and(|major| major >= 3)
}

impl Engine for Splash {
    fn name(&self) -> &'static str {
        NAME
    }

    fn context_length(&self) -> Option<u32> {
        Some(self.server.max_context)
    }

    fn startup_timeout(&self) -> Duration {
        runtime::MAX_STARTUP
    }

    fn check_platform(&self) -> Result<()> {
        ensure!(
            super::macos_version("Splash")? >= (26, 4),
            "Splash requires macOS 26.4 or later"
        );
        let chip = std::process::Command::new("/usr/sbin/sysctl")
            .args(["-n", "machdep.cpu.brand_string"])
            .output()?;
        ensure!(
            chip.status.success() && supported_chip(&String::from_utf8(chip.stdout)?),
            "Splash requires an Apple M3 or newer"
        );
        Ok(())
    }

    fn project(&self) -> runtime::Project<'_> {
        runtime::Project::Archive {
            release: &self.release,
            executable: "python/bin/python3",
        }
    }

    fn check_runtime(&self, directory: &Path) -> Result<()> {
        let release: Value = serde_json::from_str(
            &security::read(&directory.join("release.json"))?
                .context("Missing Splash release metadata")?,
        )?;
        ensure!(
            release["version"] == self.release.version,
            "Wrong Splash version in runtime"
        );
        for file in [
            "python/bin/python3",
            "install/launcher.py",
            "engine/splash",
            "engine/splash.metallib",
            "engine/host-step.metallib",
            "server/server.py",
        ] {
            ensure!(
                directory.join(file).is_file(),
                "Missing Splash runtime file: {file}"
            );
        }
        Ok(())
    }

    fn required_metadata(&self, role: Role) -> &'static [&'static str] {
        match role {
            Role::Main => &["config.json", "tokenizer.json", "tokenizer_config.json"],
            // DFlash2 uses the target's tokenizer.
            Role::Draft => &["config.json"],
        }
    }

    fn check_model(&self, role: Role, config: &Value) -> Result<()> {
        match role {
            Role::Main => {
                let text = &config["text_config"];
                ensure!(
                    config["model_type"] == "qwen4_moe"
                        && config["architectures"] == json!(["Qwen4MoeForConditionalGeneration"])
                        && config["quantization"]["bits"] == 4
                        && config["quantization"]["mode"] == "affine"
                        && text["hidden_size"] == 2048
                        && text["num_hidden_layers"] == 40
                        && text["vocab_size"] == 248320,
                    "Splash requires the 4-bit MLX Qwen4-35B-A3B model"
                );
            }
            Role::Draft => {
                ensure!(
                    config["architectures"] == json!(["DFlash2DraftModel"])
                        && config["hidden_size"] == 2048
                        && config["vocab_size"] == 248320
                        && config["dflash_config"]["block_size"] == 8
                        && config["dflash_config"]["target_layer_ids"]
                            == json!([19, 23, 27, 31, 35]),
                    "Splash requires the Qwen4-35B-A3B DFlash2 draft"
                );
            }
        }
        Ok(())
    }

    fn readiness_path(&self) -> &'static str {
        "/ready"
    }

    fn command(&self, launch: Launch<'_>) -> Result<Command> {
        let Launch {
            recipe,
            runtime,
            snapshot,
            draft,
            socket,
            key,
        } = launch;
        // Splash takes a per-home server lock even for Unix sockets.
        let instances = runtime.directory.join("instances");
        security::private_dir(&instances)?;
        let state = instances.join(recipe.name.as_str());
        security::private_dir(&state)?;
        let mut command = security::command(&runtime.executable);
        command
            .current_dir(&runtime.directory)
            .args([
                "-I",
                "install/launcher.py",
                "serve",
                "--model",
                &recipe.model.source.id,
            ])
            .args([
                "--served-model-name",
                recipe.name.as_str(),
                "--announce-served-name",
            ])
            .arg("--model-dir")
            .arg(snapshot)
            .arg("--draft-model")
            .arg(draft.context("Missing local draft snapshot")?)
            .args(["--offline", "--language-only", "--no-webui"])
            .arg("--host")
            .arg(format!(
                "unix:{}",
                socket.to_str().context("Invalid socket path")?
            ))
            .args([
                "--allowed-host",
                "engine",
                "--idle-release",
                "off",
                "--max-cache-disk",
                "0",
            ])
            .args(["--max-concurrent-requests", "1", "--max-context"])
            .arg(self.server.max_context.to_string())
            .env("HOME", &state)
            .env("SPLASH_API_KEY", key)
            .env("PYTHONNOUSERSITE", "1")
            .env("HF_HUB_OFFLINE", "1")
            .env("HF_HUB_DISABLE_TELEMETRY", "1")
            .env_remove("HF_TOKEN")
            .env_remove("HUGGING_FACE_HUB_TOKEN");
        Ok(command)
    }

    fn memory_failure(&self, output: &str) -> bool {
        output.contains("not enough free memory to start")
            || output.contains("host available memory does not satisfy the system reserve")
            || output.contains("likely because memory ran out")
    }

    fn startup_stage(&self, output: &str) -> Option<Stage> {
        if output.contains("Ready ·") {
            Some(Stage::Readiness)
        } else if output.contains("Warming up ·") {
            Some(Stage::Warmup)
        } else if output.contains("Loading ·") {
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
        recipe::{ModelName, Recipe},
        runtime::Environment,
    };
    use std::ffi::OsStr;

    #[test]
    fn platform_check_recognizes_apple_silicon_generations() {
        for chip in ["Apple M3", "Apple M5 Pro\n", "Apple M10 Max"] {
            assert!(supported_chip(chip));
        }
        for chip in ["Apple M1 Max", "Apple M2 Ultra", "Apple M", "Intel"] {
            assert!(!supported_chip(chip));
        }
    }

    #[test]
    fn recipes_can_only_select_reviewed_runtime_and_valid_sources() {
        let temp = tempfile::tempdir().unwrap();
        let home = temp.path();
        let models = home.join("cookbooks/models");
        let engines = home.join("cookbooks/engines");
        security::private_dir(&models).unwrap();
        security::private_dir(&engines).unwrap();
        let name = "small".parse().unwrap();
        let recipe = models.join("small.toml");
        let good = include_str!("../../cookbooks/models/qwen4.toml");
        for invalid in [
            good.replace("1.8.2", "latest"),
            good.replace("32768", "0"),
            good.replace("32768", "1048577"),
            good.replace("[draft]", "[other]"),
            good.replace("incoai/", "https://example.com/"),
            good.replace("c5a9152602aa9af9165e518f1df3aa09688217fe", "main"),
            good.replace("[model]", "[model]\ncommand = 'splash'"),
            good.replace("[runtime]", "[runtime]\nurl = 'https://example.com'"),
            format!("{good}\nhost = '0.0.0.0'"),
            format!("{good}\napi-key = 'ignored'"),
        ] {
            security::write(&recipe, &invalid).unwrap();
            assert!(Recipe::load(home, &name).is_err());
        }
        security::write(&recipe, good).unwrap();
        assert!(Recipe::load(home, &name).is_ok());
        security::write(
            &engines.join(FILE),
            &ENGINE.replace("github.com", "example.com"),
        )
        .unwrap();
        assert!(Recipe::load(home, &name).is_err());
        assert!("splash".parse::<ModelName>().is_err());
    }

    #[test]
    fn launcher_serves_both_local_paths_offline_with_a_private_key_and_socket() {
        let temp = tempfile::tempdir().unwrap();
        let home = temp.path();
        let recipe = Recipe::load(home, &"qwen4".parse().unwrap()).unwrap();
        let runtime = Environment {
            directory: home.to_owned(),
            executable: home.join("python"),
        };
        let launch = Launch {
            recipe: &recipe,
            runtime: &runtime,
            snapshot: Path::new("/model path"),
            draft: Some(Path::new("/draft path")),
            socket: Path::new("/private/engine.sock"),
            key: "launch-key",
        };
        let command = recipe.engine.command(launch).unwrap();
        let command = command.as_std();
        let args = command
            .get_args()
            .map(|s| s.to_str().unwrap())
            .collect::<Vec<_>>();
        for pair in [
            ["--host", "unix:/private/engine.sock"],
            ["--allowed-host", "engine"],
            ["--model-dir", "/model path"],
            ["--draft-model", "/draft path"],
            ["--served-model-name", "qwen4"],
            ["--max-context", "32768"],
            ["--idle-release", "off"],
            ["--max-cache-disk", "0"],
        ] {
            assert!(args.windows(2).any(|a| a == pair));
        }
        for flag in [
            "--offline",
            "--language-only",
            "--no-webui",
            "--announce-served-name",
        ] {
            assert!(args.contains(&flag));
        }
        assert!(!args.contains(&"launch-key"));
        let env = |key: &str| {
            command
                .get_envs()
                .find(|(k, _)| k == &key)
                .and_then(|(_, v)| v)
        };
        assert_eq!(env("SPLASH_API_KEY"), Some(OsStr::new("launch-key")));
        assert_eq!(env("HF_HUB_OFFLINE"), Some(OsStr::new("1")));
        assert_eq!(env("HF_TOKEN"), None);
        assert_eq!(env("HUGGING_FACE_HUB_TOKEN"), None);
        assert_eq!(recipe.engine.readiness_path(), "/ready");
        for (enabled, effort) in [(false, "none"), (true, "high")] {
            let mut request = json!({});
            recipe.engine.set_thinking(&mut request, enabled);
            assert_eq!(request, json!({"reasoning_effort": effort}));
        }
    }
}
