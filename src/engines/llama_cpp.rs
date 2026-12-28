//! Run a local GGUF checkpoint with the reviewed native llama-server release.
use std::{path::Path, time::Duration};

use anyhow::{Context, Result, ensure};
use serde::Deserialize;
use serde_json::{Value, json};
use tokio::process::Command;

use super::{Engine, Launch, Stage};
use crate::{
    native::Release,
    recipe::{Role, Source},
    requirements::{Backend, LinuxTarget, Target},
    runtime, security,
};

pub(super) const NAME: &str = "llama.cpp";
pub(super) const FILE: &str = "llama.cpp.toml";
pub(super) const ENGINE: &str = include_str!("../../cookbooks/engines/llama.cpp.toml");
pub(super) fn definition(file: &str) -> Option<&'static str> {
    Some(match file {
        FILE => ENGINE,
        "llama.cpp-cpu.toml" => include_str!("../../cookbooks/engines/llama.cpp-cpu.toml"),
        "llama.cpp-cuda.toml" => include_str!("../../cookbooks/engines/llama.cpp-cuda.toml"),
        "llama.cpp-vulkan.toml" => include_str!("../../cookbooks/engines/llama.cpp-vulkan.toml"),
        _ => return None,
    })
}

const EXECUTABLE: &str = "llama-server";

#[derive(Deserialize)]
#[serde(deny_unknown_fields, rename_all = "kebab-case")]
struct Runtime {
    llama_cpp: String,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields, rename_all = "kebab-case")]
struct Server {
    max_context: u32,
}

pub(super) struct LlamaCpp {
    target: crate::requirements::Target,
    release: Release,
    server: Server,
    files: Vec<String>,
}

impl LlamaCpp {
    pub(super) fn resolve(
        definition: &str,
        parent: Option<String>,
        runtime: toml::Table,
        server: toml::Table,
        model: &Source,
    ) -> Result<Self> {
        let (release, target) = Release::reviewed(NAME, definition, parent)?;
        let runtime: Runtime = runtime
            .try_into()
            .context("Invalid llama.cpp runtime settings")?;
        ensure!(
            runtime.llama_cpp == release.version,
            "Unsupported llama.cpp version. Expected {}",
            release.version
        );
        let server: Server = server
            .try_into()
            .context("Invalid llama.cpp server settings")?;
        ensure!(
            (1..=1048576).contains(&server.max_context),
            "max-context must be between 1 and 1048576"
        );
        Ok(Self {
            target,
            release,
            server,
            files: model
                .selected_files()?
                .context("llama.cpp requires model.file")?,
        })
    }
}

impl Engine for LlamaCpp {
    fn name(&self) -> &'static str {
        NAME
    }

    fn context_length(&self) -> Option<u32> {
        Some(self.server.max_context)
    }

    fn startup_timeout(&self) -> Duration {
        runtime::MAX_STARTUP
    }

    fn target(&self) -> &crate::requirements::Target {
        &self.target
    }

    fn project(&self) -> runtime::Project<'_> {
        runtime::Project::Archive {
            release: &self.release,
            executable: EXECUTABLE,
        }
    }

    fn check_runtime(&self, directory: &Path) -> Result<()> {
        let executable = directory.join(EXECUTABLE);
        security::open_readonly(&executable)?.context("Missing llama-server")?;
        let output = security::command(&executable)
            .arg("--version")
            .as_std_mut()
            .output()
            .context("Cannot check llama-server version")?;
        ensure!(
            output.status.success(),
            "Cannot start llama-server: {}",
            String::from_utf8_lossy(&output.stderr).trim()
        );
        let build = self.release.version.trim_start_matches('b');
        ensure!(
            String::from_utf8_lossy(&output.stderr).contains(&format!("(build {build},")),
            "Expected llama.cpp build {} and its native libraries",
            self.release.version
        );
        Ok(())
    }

    fn required_metadata(&self, _role: Role) -> &'static [&'static str] {
        // The tokenizer and model metadata are embedded in the GGUF.
        &[]
    }

    fn check_model(&self, _role: Role, snapshot: &Path) -> Result<()> {
        crate::gguf::inspect(snapshot, &self.files)?;
        Ok(())
    }

    fn command(&self, launch: Launch<'_>) -> Result<Command> {
        let mut command = security::command(&launch.runtime.executable);
        // --host accepts a comma-separated list. Pass only Cook's socket
        // basename so punctuation in COOK_HOME cannot add a TCP listener.
        command
            .current_dir(launch.socket.parent().context("Missing socket directory")?)
            .arg("--host")
            .arg(launch.socket.file_name().context("Missing socket name")?)
            .arg("--model")
            // llama.cpp discovers the remaining shards beside the first.
            .arg(
                launch
                    .snapshot
                    .join(crate::artifacts::basename(&self.files[0])),
            )
            .args(["--alias", launch.recipe.name.as_str(), "--ctx-size"])
            .arg(self.server.max_context.to_string())
            .args([
                "--parallel",
                "1",
                "--offline",
                "--no-ui",
                "--no-slots",
                "--no-mmproj",
            ])
            .args(["--jinja", "--reasoning-format", "deepseek"])
            .env("HOME", &launch.runtime.directory)
            .env("LLAMA_API_KEY", launch.key);
        if let Target::Linux(LinuxTarget::Llama { backend, .. }) = &self.target {
            // Select a device explicitly so a missing GPU cannot silently become a CPU run.
            match backend {
                Backend::Cpu => command.args(["--device", "none", "--gpu-layers", "0"]),
                Backend::Cuda => command.args(["--device", "CUDA0"]),
                Backend::Vulkan => command.args(["--device", "Vulkan0"]),
            };
        }
        Ok(command)
    }

    fn memory_failure(&self, output: &str) -> bool {
        output.contains("failed to allocate metal buffer")
            || output.contains("failed to allocate buffer of size")
    }

    fn startup_stage(&self, output: &str) -> Option<Stage> {
        if output.contains("model loaded") || output.contains("listening on unix:") {
            Some(Stage::Readiness)
        } else if output.contains("warming up") {
            Some(Stage::Warmup)
        } else if output.contains("llama_kv_cache") {
            Some(Stage::Cache)
        } else if output.contains("loading model '") {
            Some(Stage::Loading)
        } else {
            None
        }
    }

    fn set_thinking(&self, request: &mut Value, enabled: bool) {
        request["chat_template_kwargs"] = json!({"enable_thinking": enabled});
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::recipe::{ModelName, Recipe};
    use std::ffi::OsStr;

    const RECIPE: &str = include_str!("../../cookbooks/models/qwen3/qwen3.toml");

    #[test]
    fn requires_a_reviewed_runtime_and_safe_gguf_selection() {
        let home = tempfile::tempdir().unwrap();
        let models = home.path().join("cookbooks/models/small");
        let engines = home.path().join("cookbooks/engines");
        security::private_dir(&models).unwrap();
        security::private_dir(&engines).unwrap();
        let name = "small".parse().unwrap();
        let path = models.join("small.toml");
        let load = || Recipe::load(home.path(), &name);
        let file = "Qwen3-0.6B-Q8_0.gguf";
        for invalid in [
            "../escape.gguf",
            "sub/../file.gguf",
            "sub/./file.gguf",
            "sub//file.gguf",
            ".hidden/file.gguf",
            "sub+file.gguf",
            "sub/-file.gguf",
            "/tmp/file.gguf",
            "bad\\path.gguf",
            "-option.gguf",
            ".hidden.gguf",
            "model.safetensors",
            "weights.gguf?x",
            "model-00002-of-00002.gguf",
            "sub/model-00000-of-00002.gguf",
            "model-00001-of-00000.gguf",
            "model-1-of-2.gguf",
            "model-00001-of-99999.gguf",
            "",
        ] {
            security::write(&path, &RECIPE.replace(file, invalid)).unwrap();
            assert!(load().is_err(), "{invalid}");
        }
        for valid in [
            "sub/file.gguf",
            "model-00001-of-00002.gguf",
            "UD-Q4/model-00001-of-00003.gguf",
        ] {
            security::write(&path, &RECIPE.replace(file, valid)).unwrap();
            load().unwrap();
        }
        for invalid in [
            RECIPE.replace("b13468", "latest"),
            RECIPE.replace("8192", "0"),
            RECIPE.replace("8192", "1048577"),
            RECIPE.replace("file =", "unknown ="),
            RECIPE.replace(&format!("file = \"{file}\""), ""),
            RECIPE.replace("[runtime]", "[runtime]\nurl = 'https://example.com'"),
            format!("{RECIPE}\nhost = '0.0.0.0'"),
            format!("{RECIPE}\nargs = ['--api-key', 'other']"),
            format!(
                "{RECIPE}\n[draft]\nid = 'org/draft'\nrevision = '{}'",
                "b".repeat(40)
            ),
            include_str!("../../cookbooks/models/lfm3/lfm3.toml")
                .replace("[model]", "[model]\nfile = 'model.gguf'"),
        ] {
            security::write(&path, &invalid).unwrap();
            assert!(load().is_err(), "{invalid}");
        }
        security::write(&path, RECIPE).unwrap();
        let parent = engines.join(FILE);
        security::write(&parent, ENGINE).unwrap();
        assert!(load().is_ok());
        security::write(&parent, &ENGINE.replace("github.com", "example.com")).unwrap();
        assert!(load().is_err());
        assert!(NAME.parse::<ModelName>().is_err());
    }

    #[test]
    fn linux_backends_pin_the_device_and_share_the_same_model() {
        let home = tempfile::tempdir().unwrap();
        let models = home.path().join("cookbooks/models/qwen4");
        let engines = home.path().join("cookbooks/engines");
        security::private_dir(&models).unwrap();
        security::private_dir(&engines).unwrap();
        let example = include_str!("../../cookbooks/models/qwen4/qwen4-unsloth.toml");
        let mut versions = std::collections::HashSet::new();
        let mut source = None;
        for (backend, device) in [("cpu", "none"), ("cuda", "CUDA0"), ("vulkan", "Vulkan0")] {
            let id = format!("qwen4-{backend}");
            let parent = format!("llama.cpp-{backend}.toml");
            security::write(
                &models.join(format!("{id}.toml")),
                &example.replace(FILE, &parent),
            )
            .unwrap();
            let load = || Recipe::load(home.path(), &id.parse().unwrap());
            let recipe = load().unwrap();
            assert!(versions.insert(recipe.version.clone()));
            assert_eq!(
                source.get_or_insert(recipe.model.source.clone()),
                &recipe.model.source
            );
            assert!(matches!(
                recipe.engine.target(),
                Target::Linux(LinuxTarget::Llama { .. })
            ));
            if !cfg!(target_os = "linux") {
                assert!(recipe.check_platform().is_err());
            }
            let runtime = runtime::Environment {
                directory: home.path().into(),
                executable: home.path().join(EXECUTABLE),
            };
            let command = recipe
                .engine
                .command(Launch {
                    recipe: &recipe,
                    runtime: &runtime,
                    snapshot: Path::new("/model"),
                    draft: None,
                    socket: Path::new("/private/e0.sock"),
                    key: "test-key",
                })
                .unwrap();
            let args: Vec<_> = command
                .as_std()
                .get_args()
                .map(|s| s.to_str().unwrap())
                .collect();
            assert!(args.windows(2).any(|a| a == ["--device", device]));
            assert_eq!(
                args.windows(2).any(|a| a == ["--gpu-layers", "0"]),
                backend == "cpu"
            );
            let original = definition(&parent).unwrap();
            for host in ["github.com", "deb.debian.org"] {
                security::write(
                    &engines.join(&parent),
                    &original.replace(host, "example.com"),
                )
                .unwrap();
                assert!(load().is_err());
            }
        }
        assert!(definition("llama.cpp-unknown.toml").is_none());
    }

    #[cfg(target_os = "linux")]
    #[tokio::test]
    #[ignore = "downloads the Linux llama.cpp CPU runtime and libgomp1 if missing"]
    async fn linux_cpu_runtime_with_or_without_system_libgomp() -> Result<()> {
        use tokio::time::Instant;
        use tokio_util::sync::CancellationToken;

        let home = tempfile::tempdir()?;
        let models = home.path().join("cookbooks/models/small");
        security::private_dir(&models)?;
        security::write(
            &models.join("small.toml"),
            &RECIPE.replace(FILE, "llama.cpp-cpu.toml"),
        )?;
        let recipe = Recipe::load(home.path(), &"small".parse().unwrap())?;
        let log = home.path().join("setup.log");
        let cancel = CancellationToken::new();
        let deadline = Instant::now() + Duration::from_secs(120);
        for _ in 0..2 {
            let runtime = recipe
                .engine
                .project()
                .prepare(home.path(), &log, &cancel, deadline)
                .await?;
            recipe.engine.check_runtime(&runtime.directory)?;
        }
        assert!(!home.path().join("models").exists());
        Ok(())
    }

    #[test]
    fn server_uses_a_local_file_and_a_single_authenticated_socket() {
        let home = tempfile::tempdir().unwrap();
        let models = home.path().join("cookbooks/models/split");
        security::private_dir(&models).unwrap();
        security::write(
            &models.join("split.toml"),
            &RECIPE.replace("Qwen3-0.6B-Q8_0.gguf", "Q4/model-00001-of-00002.gguf"),
        )
        .unwrap();
        for (name, model) in [
            ("qwen3", "/model path/Qwen3-0.6B-Q8_0.gguf"),
            ("split", "/model path/model-00001-of-00002.gguf"),
        ] {
            check_command(home.path(), name, model);
        }
    }

    fn check_command(home: &Path, name: &str, model: &str) {
        let recipe = Recipe::load(home, &name.parse().unwrap()).unwrap();
        let engine = recipe.engine.as_ref();
        let runtime = runtime::Environment {
            directory: home.to_owned(),
            executable: home.join(EXECUTABLE),
        };
        let command = engine
            .command(Launch {
                recipe: &recipe,
                runtime: &runtime,
                snapshot: Path::new("/model path"),
                draft: None,
                socket: Path::new("/private, home/e0.sock"),
                key: "test-key",
            })
            .unwrap();
        let command = command.as_std();
        assert_eq!(command.get_program(), runtime.executable);
        assert_eq!(command.get_current_dir(), Some(Path::new("/private, home")));
        let args: Vec<_> = command.get_args().map(|s| s.to_str().unwrap()).collect();
        for pair in [
            ["--host", "e0.sock"],
            ["--model", model],
            ["--alias", name],
            ["--ctx-size", "8192"],
            ["--parallel", "1"],
        ] {
            assert!(args.windows(2).any(|a| a == pair));
        }
        for flag in ["--offline", "--no-ui", "--no-mmproj", "--no-slots"] {
            assert!(args.contains(&flag));
        }
        assert!(!args.contains(&"test-key"));
        assert!(
            command
                .get_envs()
                .any(|(k, v)| k == "LLAMA_API_KEY" && v == Some(OsStr::new("test-key")))
        );
        assert_eq!(engine.readiness_path(), "/health");
        for enabled in [true, false] {
            let mut request = json!({});
            engine.set_thinking(&mut request, enabled);
            assert_eq!(
                request,
                json!({"chat_template_kwargs":{"enable_thinking":enabled}})
            );
        }
    }
}
