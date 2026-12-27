//! Experimental Qwen4 on native Linux AMD Strix Halo.
mod package;
pub(crate) use package::{check_file, digest, files};

use std::{
    fs,
    path::{Path, PathBuf},
    time::Duration,
};

use anyhow::{Context, Result, bail, ensure};
use serde::Deserialize;
use serde_json::{Value, json};
use tokio::process::Command;

use super::{Engine, Launch, Stage};
use crate::{
    recipe::{Role, Source},
    requirements::Target,
    runtime, security,
};

pub(super) const NAME: &str = "halogen";
pub(super) const FILE: &str = "halogen.toml";
pub(super) const ENGINE: &str = include_str!("../../../cookbooks/engines/halogen.toml");
const SERVER: &str = include_str!("server.py");

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Runtime {
    halogen: String,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields, rename_all = "kebab-case")]
struct Server {
    max_context: u32,
}

pub(super) struct Halogen {
    target: Target,
    image: String,
    max_context: u32,
}

// KFD encodes gfx1151 as major 11, minor 05, stepping 01. Match the
// render node on that same GPU, including on machines with a discrete GPU.
fn render_minor(properties: &str) -> Option<u32> {
    let value = |key| {
        properties.lines().find_map(|line| {
            let mut fields = line.split_whitespace();
            if fields.next()? != key {
                return None;
            }
            fields.next()?.parse::<u32>().ok()
        })
    };
    if value("gfx_target_version")? != 110501 {
        return None;
    }
    value("drm_render_minor").filter(|minor| *minor >= 128)
}

pub(crate) fn render_device() -> Result<PathBuf> {
    let access = |path: &Path| -> Result<()> {
        fs::OpenOptions::new()
            .read(true)
            .write(true)
            .open(path)
            .with_context(|| format!("Halogen needs read/write access to {}", path.display()))?;
        Ok(())
    };
    access(Path::new("/dev/kfd"))?;
    for node in
        fs::read_dir("/sys/class/kfd/kfd/topology/nodes").context("Cannot read AMD KFD topology")?
    {
        let path = node?.path().join("properties");
        if let Some(minor) = render_minor(&fs::read_to_string(path)?) {
            let device = PathBuf::from(format!("/dev/dri/renderD{minor}"));
            access(&device)?;
            return Ok(device);
        }
    }
    bail!("Halogen requires AMD Strix Halo (gfx1151) on native Linux")
}

impl Halogen {
    pub(super) fn resolve(
        parent: Option<String>,
        runtime: toml::Table,
        server: toml::Table,
        source: &Source,
    ) -> Result<Self> {
        let bundled: toml::Value = toml::from_str(ENGINE)?;
        if let Some(local) = parent {
            ensure!(
                toml::from_str::<toml::Value>(&local)? == bundled,
                "Halogen image and target are protected"
            );
        }
        let cook = &bundled["tool"]["cook"];
        let runtime: Runtime = runtime
            .try_into()
            .context("Invalid Halogen runtime settings")?;
        ensure!(
            cook["version"].as_str() == Some(&runtime.halogen),
            "Expected the bundled Halogen version"
        );
        let server: Server = server
            .try_into()
            .context("Invalid Halogen server settings")?;
        ensure!(
            (1..=262144).contains(&server.max_context),
            "Halogen requires max-context between 1 and 262144 without YaRN"
        );
        files(source)?;
        Ok(Self {
            target: Target::read(&bundled)?,
            image: cook["image"]
                .as_str()
                .context("Missing Halogen image")?
                .to_owned(),
            max_context: server.max_context,
        })
    }

    fn run(&self, device: &Path) -> Command {
        let mut command = runtime::podman();
        command
            .args([
                "--runtime=crun",
                "run",
                "--rm",
                "--pull=never",
                "--network=none",
                "--http-proxy=false",
                "--security-opt=no-new-privileges",
                "--group-add=keep-groups",
                "--ipc=private",
                "--shm-size=1g",
                "--ulimit=memlock=-1:-1",
                "--device=/dev/kfd",
                "--device",
            ])
            .arg(device)
            .arg("--entrypoint=/usr/local/bin/python3");
        command
    }

    fn serve(&self, launch: Launch<'_>, device: &Path) -> Result<Command> {
        let mut command = self.run(device);
        let mut mount = |path: &Path, target: &str| -> Result<()> {
            let path = path.to_str().context("Podman needs a UTF-8 path")?;
            ensure!(
                path.starts_with('/') && !path.contains(':'),
                "Invalid Podman mount path"
            );
            command.arg("--volume").arg(format!("{path}:{target}"));
            Ok(())
        };
        let dir = launch
            .socket
            .parent()
            .context("Missing private socket directory")?;
        mount(dir, "/run/cook:rw")?;
        mount(launch.snapshot, "/models:ro")?;
        // The key stays out of both argv and the container's environment.
        security::write(&dir.join("key"), launch.key)?;
        command.args([
            "--env",
            "HALOGEN_API_KEY_FILE=/run/cook/key",
            "--env",
            &format!("HALOGEN_CHECKPOINT=/models/{}", package::CHECKPOINT),
            // Cook stores selected files by basename in the snapshot.
            "--env",
            "HALOGEN_TOKENIZER=/models",
            "--env",
            "HALOGEN_DRAFTER=mtp",
            "--env",
            "HALOGEN_KV_SLOTS=1",
            "--env",
            &format!("HALOGEN_CTX={}", self.max_context),
            "--env",
            &format!("HALOGEN_MODEL_ID={}", launch.recipe.name),
            &self.image,
            "-I",
            "-u",
            "-c",
            SERVER,
        ]);
        Ok(command)
    }
}

impl Engine for Halogen {
    fn name(&self) -> &'static str {
        NAME
    }
    fn context_length(&self) -> Option<u32> {
        Some(self.max_context)
    }
    fn startup_timeout(&self) -> Duration {
        runtime::MAX_STARTUP
    }
    fn target(&self) -> &Target {
        &self.target
    }
    fn project(&self) -> runtime::Project<'_> {
        runtime::Project::Podman(&self.image)
    }

    fn check_runtime(&self, _directory: &Path) -> Result<()> {
        // Check the actual rootless device mapping before acquiring 39 GB.
        let output = self.run(&render_device()?)
            .args([&self.image, "-I", "-c",
                "import os, glob; os.open('/dev/kfd', os.O_RDWR); os.open(glob.glob('/dev/dri/renderD*')[0], os.O_RDWR)"])
            .as_std_mut().output().context("Cannot run Halogen with Podman")?;
        ensure!(
            output.status.success(),
            "Cannot access the GPU in rootless Podman: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        Ok(())
    }
    fn required_metadata(&self, _role: Role) -> &'static [&'static str] {
        &[]
    }
    fn check_model(&self, _role: Role, snapshot: &Path) -> Result<()> {
        package::check(snapshot)
    }
    fn command(&self, launch: Launch<'_>) -> Result<Command> {
        self.serve(launch, &render_device()?)
    }
    fn memory_failure(&self, output: &str) -> bool {
        output.contains("out of memory") || output.contains("refusing to pin")
    }
    fn startup_stage(&self, output: &str) -> Option<Stage> {
        if output.contains("serve_api: version") {
            Some(Stage::Warmup)
        } else if output.contains("waiting for engine on") {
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
    use crate::recipe::{ModelName, Recipe};
    use std::os::unix::fs::PermissionsExt;

    const RECIPE: &str = include_str!("../../../cookbooks/models/qwen4/qwen4-halogen.toml");

    #[test]
    fn binds_the_reviewed_image_and_complete_ht4_package() -> Result<()> {
        let name = "qwen4-halogen".parse().unwrap();
        let resolve = |text: &str, parent: &str| {
            Recipe::from_registry(&name, "qwen4", "qwen4-halogen", text, parent)
        };
        let recipe = resolve(RECIPE, ENGINE)?;
        assert!(NAME.parse::<ModelName>().is_err());
        assert!(resolve(RECIPE, &ENGINE.replace("ghcr.io", "example.org")).is_err());
        let target = serde_json::to_value(recipe.engine.target())?;
        assert_eq!(target["os"], "linux");
        assert_eq!(target["gfx"], "gfx1151");
        assert!(target.get("minimum-nvidia-driver").is_none());
        let parts = recipe.model.source.selected_files()?.unwrap();
        assert_eq!(parts.len(), 9);
        let bytes: u64 = parts.iter().map(|p| digest(p).unwrap().0).sum();
        assert_eq!(Some(bytes), recipe.requirements.disk_bytes);
        assert_eq!(recipe.engine.context_length(), Some(32768));
        for bad in [
            RECIPE.replace("0.25.0", "latest"),
            RECIPE.replace("32768", "0"),
            RECIPE.replace("32768", "262145"),
            RECIPE.replace(package::CHECKPOINT, "../other.hgn"),
            RECIPE.replace(package::CHECKPOINT, "some.gguf"),
            RECIPE.replace("peonist-ai", "other"),
            RECIPE.replace("7f2bb081", "11111111"),
            format!("{RECIPE}\nport=8731"),
            format!(
                "{RECIPE}\n[draft]\nid='owner/draft'\nrevision='{}'",
                "a".repeat(40)
            ),
        ] {
            assert!(resolve(&bad, ENGINE).is_err(), "{bad}");
        }
        Ok(())
    }

    #[test]
    fn selects_only_a_strix_halo_render_node() {
        assert_eq!(
            render_minor("drm_render_minor 129\ngfx_target_version 110501\n"),
            Some(129)
        );
        for unsupported in [
            "gfx_target_version 110500\ndrm_render_minor 128",
            "gfx_target_version 110501\ndrm_render_minor 0",
            "gfx_target_version 110501",
            "drm_render_minor 128",
        ] {
            assert_eq!(render_minor(unsupported), None);
        }
    }

    #[test]
    fn runs_offline_with_a_private_key_and_read_only_weights() -> Result<()> {
        let temp = tempfile::tempdir()?;
        let recipe = Recipe::load(temp.path(), &"qwen4-halogen".parse().unwrap())?;
        let value: toml::Value = toml::from_str(RECIPE)?;
        let engine = Halogen::resolve(
            None,
            value["runtime"].as_table().unwrap().clone(),
            value["server"].as_table().unwrap().clone(),
            &recipe.model.source,
        )?;
        let runtime = runtime::Environment {
            directory: temp.path().to_owned(),
            executable: "podman".into(),
        };
        let dir = temp.path().join("socket");
        security::private_dir(&dir)?;
        let command = engine.serve(
            Launch {
                recipe: &recipe,
                runtime: &runtime,
                draft: None,
                snapshot: &temp.path().join("weights"),
                socket: &dir.join("s"),
                key: "test-secret",
            },
            Path::new("/dev/dri/renderD129"),
        )?;
        let args: Vec<_> = command
            .as_std()
            .get_args()
            .map(|arg| arg.to_str().unwrap())
            .collect();
        for expected in [
            "--remote=false",
            "--network=none",
            "--pull=never",
            "--device=/dev/kfd",
            "/dev/dri/renderD129",
            "HALOGEN_API_KEY_FILE=/run/cook/key",
            "HALOGEN_CTX=32768",
            "HALOGEN_MODEL_ID=qwen4-halogen",
            "HALOGEN_TOKENIZER=/models",
            "HALOGEN_DRAFTER=mtp",
            "HALOGEN_CHECKPOINT=/models/qwen4-35b-a3b-ht4.hgn",
        ] {
            assert!(args.contains(&expected), "{expected}");
        }
        assert!(args.iter().any(|a| a.ends_with("/weights:/models:ro")));
        assert!(args.iter().any(|a| a.ends_with("/socket:/run/cook:rw")));
        assert!(
            !args
                .iter()
                .any(|a| a.contains("test-secret") || a.starts_with("--publish") || *a == "-p")
        );
        let key = dir.join("key");
        assert_eq!(fs::read_to_string(&key)?, "test-secret");
        assert_eq!(key.metadata()?.permissions().mode() & 0o777, 0o600);
        for (enabled, expected) in [(true, "high"), (false, "none")] {
            let mut request = json!({});
            engine.set_thinking(&mut request, enabled);
            assert_eq!(request["reasoning_effort"], expected);
        }
        Ok(())
    }
}
