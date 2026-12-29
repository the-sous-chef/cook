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
    requirements::{Backend, LinuxTarget, Target, memory::Memory},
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

// Linux reports the whole host to llama.cpp in many containers. Rust also
// accounts for CPU affinity and the process's cgroup v1/v2 CPU quota.
fn linux_thread_limit() -> Option<usize> {
    if !cfg!(target_os = "linux") {
        return None;
    }
    let available = std::thread::available_parallelism().ok()?.get();
    // SAFETY: sysconf takes a constant selector and has no pointer arguments.
    let online = usize::try_from(unsafe { libc::sysconf(libc::_SC_NPROCESSORS_ONLN) }).ok()?;
    // Keep llama.cpp's own physical-core selection on an unrestricted host.
    (available < online).then_some(available)
}

impl Backend {
    fn gpu(self) -> Option<&'static str> {
        match self {
            Self::Cpu => None,
            Self::Cuda => Some("CUDA0"),
            Self::Vulkan => Some("Vulkan0"),
        }
    }
}

// The pinned server prints one indented "name: description" per device.
// Driver diagnostics can mention a device even when initialization failed.
fn check_inventory(device: &str, inventory: &str) -> Result<Option<Memory>> {
    let description = inventory
        .lines()
        .skip_while(|line| line.trim() != "Available devices:")
        .filter_map(|line| line.trim().split_once(": "))
        .find_map(|(id, description)| (id == device).then_some(description))
        .with_context(|| {
            format!(
                "llama.cpp cannot find {device}. Check GPU access and drivers or use a CPU recipe"
            )
        })?;
    if device == "Vulkan0" {
        let name = description.to_ascii_lowercase();
        ensure!(
            !["llvmpipe", "lavapipe", "swiftshader"]
                .iter()
                .any(|s| name.contains(s)),
            "{device} is a software renderer. Enable the Vulkan GPU driver or use a CPU recipe"
        );
    }
    // A device can be usable even when the driver omits memory figures.
    let memory = description
        .rsplit_once('(')
        .and_then(|(_, sizes)| sizes.strip_suffix(" MiB free)"))
        .and_then(|sizes| sizes.split_once(" MiB, "))
        .and_then(|(total, available)| Memory::from_mib(total, available));
    Ok(memory)
}

pub(super) async fn check_gpu(
    backend: Backend,
    runtime: &runtime::Environment,
) -> Result<Option<Memory>> {
    let Some(device) = backend.gpu() else {
        return Ok(None);
    };
    let mut command = security::command(&runtime.executable);
    command
        .arg("--list-devices")
        .env("HOME", &runtime.directory)
        .kill_on_drop(true);
    let output = tokio::time::timeout(Duration::from_secs(30), command.output())
        .await
        .with_context(|| format!("Timed out checking {device} with llama-server"))?
        .context("Cannot list llama.cpp devices")?;
    ensure!(
        output.status.success(),
        "Cannot check {device} with llama-server: {}",
        String::from_utf8_lossy(&output.stderr).trim()
    );
    check_inventory(device, &String::from_utf8_lossy(&output.stdout))
}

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
            if let Some(device) = backend.gpu() {
                command.args(["--device", device]);
            } else {
                command.args(["--device", "none", "--gpu-layers", "0"]);
            }
            if let Some(limit) = linux_thread_limit() {
                let threads = limit.to_string();
                command.args(["--threads", &threads, "--threads-batch", &threads]);
            }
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
    fn gpu_inventory_requires_the_selected_hardware_device() {
        let list = "Available devices:\n  CUDA0: NVIDIA GeForce RTX 5090 (32000 MiB, 31000 MiB free)\n  Vulkan0: AMD Radeon RX 7900 XTX";
        assert_eq!(
            check_inventory("CUDA0", list).unwrap(),
            Memory::from_mib("32000", "31000")
        );
        assert_eq!(check_inventory("Vulkan0", list).unwrap(), None);
        let vulkan = "Available devices:\n  Vulkan0: AMD (16384 MiB, 500 MiB free)";
        assert_eq!(
            check_inventory("Vulkan0", vulkan).unwrap(),
            Memory::from_mib("16384", "500")
        );
        for device in ["CUDA0", "Vulkan0"] {
            check_inventory(device, list).unwrap();
            for invalid in [
                "Available devices:\n  (none)",
                "CUDA0: failed to initialize\nAvailable devices:\n  CUDA1: NVIDIA",
                "Available devices:\n  CUDA01: NVIDIA\n  Vulkan1: AMD",
            ] {
                assert!(
                    check_inventory(device, invalid)
                        .unwrap_err()
                        .to_string()
                        .contains(device)
                );
            }
        }
        for name in ["llvmpipe (LLVM 19)", "lavapipe", "SwiftShader Device"] {
            let list = format!("Available devices:\n  Vulkan0: {name}\n  Vulkan1: AMD");
            assert!(check_inventory("Vulkan0", &list).is_err());
        }
    }

    #[tokio::test]
    async fn preflight_uses_the_pinned_server_and_skips_device_checks_for_cpu() -> Result<()> {
        use std::{fs, os::unix::fs::PermissionsExt};

        let home = tempfile::tempdir()?;
        let models = home.path().join("cookbooks/models/small");
        security::private_dir(&models)?;
        let runtime = runtime::Environment {
            directory: home.path().into(),
            executable: home.path().join(EXECUTABLE),
        };
        security::write(
            &runtime.executable,
            r#"#!/bin/sh
case "$1" in
  --version) echo 'llama-server (build 13468, test)' >&2 ;;
  --list-devices) echo 'Available devices:'; echo '  CUDA0: NVIDIA'; : > "$0.probed" ;;
  *) exit 1 ;;
esac
"#,
        )?;
        fs::set_permissions(&runtime.executable, fs::Permissions::from_mode(0o700))?;
        for backend in ["cpu", "cuda", "vulkan"] {
            security::write(
                &models.join("small.toml"),
                &RECIPE.replace(FILE, &format!("llama.cpp-{backend}.toml")),
            )?;
            let recipe = Recipe::load(home.path(), &"small".parse().unwrap())?;
            let result = crate::engines::preflight(recipe.engine.as_ref(), &runtime).await;
            assert_eq!(
                runtime.executable.with_extension("probed").exists(),
                backend != "cpu"
            );
            if backend == "vulkan" {
                assert!(result.unwrap_err().to_string().contains("Vulkan0"));
            } else {
                result?;
            }
        }
        Ok(())
    }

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
            let limit = linux_thread_limit().map(|n| n.to_string());
            for flag in ["--threads", "--threads-batch"] {
                assert_eq!(
                    args.windows(2)
                        .find(|pair| pair[0] == flag)
                        .map(|pair| pair[1]),
                    limit.as_deref()
                );
            }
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
