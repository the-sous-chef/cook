//! Basalt's native Blackwell engine and its locked Python API server.
mod pack;
#[cfg(test)]
pub(crate) use pack::fixture;
pub(crate) use pack::inspect;

use std::{path::Path, time::Duration};

use anyhow::{Context, Result, ensure};
use serde::Deserialize;
use serde_json::{Value, json};
use tokio::process::Command;

use super::{Engine, Launch, Stage};
use crate::{
    native::Release,
    recipe::{Role, Source},
    runtime, security,
};

pub(super) const NAME: &str = "basalt";
pub(super) const FILE: &str = "basalt.toml";
const ENGINE: &str = include_str!("../../../cookbooks/engines/basalt.toml");
const SERVER: &str = include_str!("server.py");

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Runtime {
    basalt: String,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields, rename_all = "kebab-case")]
struct Server {
    max_context: u32,
    kv: Option<String>,
}

pub(super) struct Basalt {
    release: Release,
    server: Server,
    file: String,
}

impl Basalt {
    pub(super) fn resolve(
        parent: Option<String>,
        runtime: toml::Table,
        server: toml::Table,
        source: &Source,
    ) -> Result<Self> {
        let release = Release::reviewed(NAME, ENGINE, parent)?;
        let runtime: Runtime = runtime
            .try_into()
            .context("Invalid Basalt runtime settings")?;
        ensure!(
            runtime.basalt == release.version,
            "Expected Basalt {}",
            release.version
        );
        let server: Server = server
            .try_into()
            .context("Invalid Basalt server settings")?;
        ensure!(
            (1..=1048576).contains(&server.max_context),
            "max-context must be between 1 and 1048576"
        );
        ensure!(
            matches!(server.kv.as_deref(), None | Some("int8" | "fp16" | "nvfp4")),
            "Basalt kv must be int8, fp16 or nvfp4"
        );
        let file = source.file.clone().context("Basalt requires model.file")?;
        Ok(Self {
            release,
            server,
            file,
        })
    }
}

fn check_gpu(arch: &str, gpu: &str) -> Result<()> {
    ensure!(
        gpu.trim().lines().count() == 1,
        "Expected one GPU from nvidia-smi"
    );
    let (capability, driver) = gpu
        .trim()
        .split_once(',')
        .context("Cannot determine NVIDIA GPU and driver")?;
    ensure!(
        matches!(
            (arch, capability.trim()),
            ("x86_64", "12.0") | ("aarch64", "12.1")
        ),
        "Basalt requires Blackwell GPU 0 with compute capability 12.0 on x86-64 or 12.1 on Arm64"
    );
    // Linux release requirements and the 615 driver regression are documented
    // in Basalt v0.10.0's docs/platforms.md.
    let parts = driver
        .trim()
        .split('.')
        .map(str::parse::<u32>)
        .collect::<Result<Vec<_>, _>>()
        .context("Invalid NVIDIA driver version")?;
    let version = match *parts.as_slice() {
        [major, minor] => (major, minor, 0),
        [major, minor, patch] => (major, minor, patch),
        _ => anyhow::bail!("Invalid NVIDIA driver version"),
    };
    ensure!(
        version >= (580, 95, 5),
        "Basalt requires NVIDIA driver 580.95.05 or newer"
    );
    ensure!(
        version.0 != 615 || version >= (615, 71, 9),
        "Basalt can loop on this NVIDIA driver. Update to 615.71.09 or newer"
    );
    Ok(())
}

impl Engine for Basalt {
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
            cfg!(target_os = "linux"),
            "Basalt requires Linux with an NVIDIA Blackwell GPU"
        );
        #[cfg(target_arch = "x86_64")]
        ensure!(
            std::is_x86_feature_detected!("avx2"),
            "Basalt requires AVX2 on x86-64"
        );
        #[cfg(target_arch = "aarch64")]
        ensure!(
            std::arch::is_aarch64_feature_detected!("dotprod"),
            "Basalt requires Arm dot product instructions"
        );
        let output = security::command("nvidia-smi")
            .args([
                "--id=0",
                "--query-gpu=compute_cap,driver_version",
                "--format=csv,noheader,nounits",
            ])
            .as_std_mut()
            .output()
            .context("Cannot run nvidia-smi to check Blackwell support")?;
        ensure!(
            output.status.success(),
            "Cannot query GPU 0 with nvidia-smi"
        );
        check_gpu(std::env::consts::ARCH, std::str::from_utf8(&output.stdout)?)
    }

    fn project(&self) -> runtime::Project<'_> {
        runtime::Project::LockedArchive(&self.release)
    }

    fn check_runtime(&self, directory: &Path) -> Result<()> {
        for file in [
            "bin/basalt",
            "serve/server.py",
            "serve/handler.py",
            "tools/model_file.py",
            "data/flags.toml",
            "uv.lock",
        ] {
            security::open_readonly(&directory.join(file))?
                .with_context(|| format!("Missing Basalt runtime file: {file}"))?;
        }
        // Check that CUDA, cuBLAS and the locked Python packages actually
        // load before downloading weights. Use an ephemeral probe port.
        let output = security::command(directory.join("bin/basalt"))
            .current_dir(directory)
            .env("HOME", directory)
            .args(["doctor", "--port", "0"])
            .as_std_mut()
            .output()
            .context("Cannot run Basalt doctor")?;
        ensure!(
            output.status.success(),
            "Basalt runtime check failed: {}",
            String::from_utf8_lossy(&output.stderr).trim()
        );
        Ok(())
    }

    fn required_metadata(&self, _role: Role) -> &'static [&'static str] {
        &[]
    }

    fn check_model(&self, _role: Role, snapshot: &Path) -> Result<()> {
        inspect(&snapshot.join(&self.file))?;
        Ok(())
    }

    fn readiness_path(&self) -> &'static str {
        "/ready"
    }

    fn command(&self, launch: Launch<'_>) -> Result<Command> {
        let dir = &launch.runtime.directory;
        let mut command = security::command(&launch.runtime.executable);
        command
            .current_dir(dir)
            .args(["-I", "-u", "-c", SERVER])
            .arg(launch.socket)
            .arg("--engine-bin")
            .arg(dir.join("bin/basalt"))
            .arg("--model")
            .arg(launch.snapshot.join(&self.file))
            .args([
                "--alias",
                launch.recipe.name.as_str(),
                "--gpu",
                "0",
                "--vision",
                "off",
                "--image-remote-only",
            ])
            .arg("--max-context")
            .arg(self.server.max_context.to_string())
            .env("HOME", dir)
            .env("COOK_ENGINE_KEY", launch.key);
        if let Some(kv) = &self.server.kv {
            command.arg("--kv").arg(kv);
        }
        Ok(command)
    }

    fn memory_failure(&self, output: &str) -> bool {
        output.contains("cudaerrormemoryallocation") || output.contains("insufficient vram")
    }

    fn startup_stage(&self, output: &str) -> Option<Stage> {
        if output.contains("weights  loaded") {
            Some(Stage::Readiness)
        } else if output.contains("[server] ready") {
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

    const RECIPE: &str = include_str!("../../../cookbooks/models/qwen4/qwen4-basalt.toml");

    #[test]
    fn blackwell_must_match_the_release_and_driver() {
        assert!(check_gpu("x86_64", "12.0, 580.95.05\n").is_ok());
        assert!(check_gpu("x86_64", "12.0, 615.71.09").is_ok());
        assert!(check_gpu("aarch64", "12.1, 590.44").is_ok());
        for invalid in [
            "12.1, 580.95.05",
            "10.0, 600.00",
            "8.9, 590.00",
            "12.0, 575.10",
            "12.0, 580.95.04",
            "12.0, 615.71.08",
            "12.0, N/A",
            "",
            "12.0, 590.00\n8.9, 560.0",
        ] {
            assert!(check_gpu("x86_64", invalid).is_err(), "{invalid}");
        }
        assert!(check_gpu("aarch64", "12.0, 590.00").is_err());
    }

    #[test]
    fn pinned_recipe_uses_the_private_server_and_local_pack() {
        let home = tempfile::tempdir().unwrap();
        let recipe = Recipe::load(home.path(), &"qwen4-basalt".parse().unwrap()).unwrap();
        let engine = &recipe.engine;
        assert_eq!(engine.name(), NAME);
        assert_eq!(engine.readiness_path(), "/ready");
        assert_eq!(engine.context_length(), Some(8192));
        assert!(engine.required_metadata(Role::Main).is_empty());
        let runtime::Project::LockedArchive(release) = engine.project() else {
            panic!("Expected locked archive")
        };
        assert_eq!(release.version, "0.10.0");
        let env = runtime::Environment {
            directory: home.path().into(),
            executable: home.path().join(".venv/bin/python"),
        };
        let cmd = engine
            .command(Launch {
                recipe: &recipe,
                runtime: &env,
                snapshot: Path::new("/models with spaces"),
                draft: None,
                socket: Path::new("/private/e0.sock"),
                key: "secret-key",
            })
            .unwrap();
        let cmd = cmd.as_std();
        assert_eq!(cmd.get_program(), env.executable);
        assert_eq!(cmd.get_current_dir(), Some(home.path()));
        let args: Vec<_> = cmd.get_args().map(|s| s.to_str().unwrap()).collect();
        assert_eq!(&args[..5], &["-I", "-u", "-c", SERVER, "/private/e0.sock"]);
        for pair in [
            ["--alias", "qwen4-basalt"],
            ["--model", "/models with spaces/Qwen4-35B-A3B-NVFP4.basalt"],
            ["--kv", "int8"],
            ["--max-context", "8192"],
            ["--gpu", "0"],
            ["--vision", "off"],
        ] {
            assert!(args.windows(2).any(|p| p == pair));
        }
        assert!(args.contains(&"--image-remote-only"));
        assert!(!args.contains(&"secret-key"));
        assert!(
            cmd.get_envs()
                .any(|(k, v)| k == "COOK_ENGINE_KEY" && v == Some(OsStr::new("secret-key")))
        );
        for enabled in [false, true] {
            let mut body = json!({});
            engine.set_thinking(&mut body, enabled);
            assert_eq!(body["chat_template_kwargs"]["enable_thinking"], enabled);
        }
        if !cfg!(target_os = "linux") {
            assert!(engine.check_platform().is_err());
        }
    }

    #[test]
    fn rejects_unsafe_or_mismatched_basalt_recipes() {
        let home = tempfile::tempdir().unwrap();
        let path = home.path().join("cookbooks/models/test/test.toml");
        security::private_dir(path.parent().unwrap()).unwrap();
        let name = "test".parse().unwrap();
        let load = || Recipe::load(home.path(), &name);
        assert!("basalt".parse::<ModelName>().is_err());
        let file = "Qwen4-35B-A3B-NVFP4.basalt";
        for bad in [
            "../m.basalt",
            "-m.basalt",
            "m.gguf",
            "m.basalt?x",
            "/tmp/m.basalt",
            "x/m.basalt",
        ] {
            security::write(&path, &RECIPE.replace(file, bad)).unwrap();
            assert!(load().is_err(), "{bad}");
        }
        for bad in [
            RECIPE.replace(&format!("file = \"{file}\""), ""),
            RECIPE.replace("0.10.0", "latest"),
            RECIPE.replace("int8", "--other"),
            RECIPE.replace("8192", "0"),
            RECIPE.replace("8192", "1048577"),
            format!("{RECIPE}\nport=8000"),
            format!("{RECIPE}\n[draft]\nid='x/y'\nrevision='{}'", "0".repeat(40)),
            include_str!("../../../cookbooks/models/qwen3/qwen3.toml")
                .replace("Qwen3-0.6B-Q8_0.gguf", file),
        ] {
            security::write(&path, &bad).unwrap();
            assert!(load().is_err(), "{bad}");
        }
        security::write(&path, RECIPE).unwrap();
        let engines = home.path().join("cookbooks/engines");
        security::private_dir(&engines).unwrap();
        security::write(&engines.join(FILE), ENGINE).unwrap();
        load().unwrap();
        security::write(
            &engines.join(FILE),
            &ENGINE.replace("github.com", "example.com"),
        )
        .unwrap();
        assert!(load().is_err());
    }
}
