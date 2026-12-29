use anyhow::{Context, Result, bail, ensure};
use serde::Deserialize;

use super::{FILE, NAME, VllmMetal};
use crate::uv;

pub(in crate::engines) const ENGINE: &str =
    include_str!("../../../cookbooks/engines/vllm-metal.toml");

impl VllmMetal {
    pub(in crate::engines) fn resolve(
        parent_override: Option<String>,
        runtime: toml::Table,
        server: toml::Table,
    ) -> Result<Self> {
        let mut parent: toml::Value = toml::from_str(ENGINE)?;
        let mut settings = take_settings(&mut parent, "server")?;
        let mut defaults = take_settings(&mut parent, "runtime")?;
        if let Some(contents) = parent_override {
            let mut local: toml::Value =
                toml::from_str(&contents).with_context(|| format!("Invalid {FILE}"))?;
            let overrides = take_settings(&mut local, "server")?;
            // The same validated wheel and Python pins may come from the
            // paired engine or an explicit model recipe. Never merge them.
            defaults = take_settings(&mut local, "runtime")?;
            ensure!(
                local == parent,
                "{FILE} engine sources and security settings are protected"
            );
            settings.extend(overrides);
        }

        let runtime: Runtime =
            if runtime.is_empty() || runtime.get(NAME).is_some_and(toml::Value::is_str) {
                let reviewed: Runtime = defaults
                    .try_into()
                    .context("Missing or invalid vLLM-Metal engine runtime")?;
                crate::runtime::check_version(NAME, &runtime, &reviewed.metal.version)?;
                reviewed
            } else {
                runtime
                    .try_into()
                    .context("Invalid vLLM runtime settings")?
            };
        let target = crate::requirements::Target::read(&parent)?;
        runtime.validate(target.macos_floor()?)?;
        settings.extend(server);
        let server: Server = settings
            .try_into()
            .context("Invalid vLLM server settings")?;
        server.validate()?;

        // Only validated runtime pins enter uv. Model and serving settings
        // must not change the runtime cache key.
        runtime.install_settings(&mut parent)?;
        parent["tool"].as_table_mut().unwrap().remove("cook");
        Ok(Self {
            target,
            project: uv::Project::new(NAME, "private-api-v2", &parent)?,
            runtime,
            server,
        })
    }
}

#[derive(Deserialize)]
#[serde(default, rename_all = "kebab-case", deny_unknown_fields)]
pub(super) struct Server {
    pub max_model_len: Option<u32>,
    pub max_num_seqs: u32,
    pub gpu_memory_utilization: Option<f64>,
    pub dtype: Dtype,
    pub reasoning_parser: Option<ReasoningParser>,
    pub startup_timeout_secs: u64,
}

impl Default for Server {
    fn default() -> Self {
        Self {
            max_model_len: None,
            max_num_seqs: 1,
            gpu_memory_utilization: None,
            dtype: Dtype::Auto,
            reasoning_parser: None,
            startup_timeout_secs: 1800,
        }
    }
}

#[derive(Deserialize)]
#[serde(rename_all = "lowercase")]
pub(super) enum Dtype {
    Auto,
    Float16,
    Bfloat16,
}

#[derive(Deserialize)]
pub(super) enum ReasoningParser {
    #[serde(rename = "qwen3")]
    Qwen3,
}

#[derive(Deserialize)]
#[serde(rename_all = "kebab-case", deny_unknown_fields)]
pub(super) struct Runtime {
    pub python: String,
    #[serde(default)]
    exclude_triton: bool,
    pub vllm: Wheel,
    #[serde(rename = "vllm-metal")]
    pub metal: Wheel,
    pytorch: Option<Pytorch>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Wheel {
    pub version: String,
    wheel: String,
    sha256: String,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Pytorch {
    index: PytorchIndex,
    torch: String,
    torchvision: String,
    torchaudio: String,
}

#[derive(Deserialize)]
#[serde(rename_all = "kebab-case")]
enum PytorchIndex {
    Pypi,
    NightlyCpu,
}

fn take_settings(parent: &mut toml::Value, key: &str) -> Result<toml::Table> {
    let settings = parent
        .get_mut("tool")
        .and_then(|tool| tool.get_mut("cook"))
        .and_then(toml::Value::as_table_mut)
        .and_then(|cook| cook.remove(key));
    match settings {
        Some(toml::Value::Table(table)) => Ok(table),
        None => Ok(toml::Table::new()),
        Some(_) => bail!("Engine {key} defaults must be a table"),
    }
}

impl Runtime {
    fn validate(&self, minimum_macos: (u32, u32, u32)) -> Result<()> {
        ensure!(
            ["3.12", "3.13"].contains(&self.python.as_str()),
            "This handler supports Python 3.12 or 3.13"
        );
        let python_tag = self.python.replace('.', "");
        for (package, artifact, prefix) in [
            (
                "vllm",
                &self.vllm,
                format!("vllm-{}+cpu-", self.vllm.version),
            ),
            (
                "vllm-metal",
                &self.metal,
                format!(
                    "vllm_metal-{}-cp{python_tag}-cp{python_tag}-",
                    self.metal.version
                ),
            ),
        ] {
            let parts: Vec<_> = artifact.version.split('.').collect();
            ensure!(
                parts.len() == 3
                    && parts.iter().all(|part| !part.is_empty()
                        && part.len() <= 8
                        && part.bytes().all(|c| c.is_ascii_digit())),
                "{package} version must be an exact major.minor.patch release"
            );
            ensure!(
                artifact.sha256.len() == 64
                    && artifact.sha256.bytes().all(|c| c.is_ascii_hexdigit()),
                "{package} requires a SHA-256 wheel hash"
            );
            ensure!(
                artifact.wheel.len() <= 200
                    && artifact.wheel.starts_with(&prefix)
                    && artifact.wheel.ends_with("_arm64.whl")
                    && artifact.wheel.bytes().all(
                        |c| c.is_ascii_alphanumeric() || matches!(c, b'-' | b'_' | b'.' | b'+')
                    ),
                "{package} must name its expected version's macOS arm64 wheel, not a URL or path"
            );
            let platform: Vec<_> = artifact
                .wheel
                .rsplit('-')
                .next()
                .unwrap()
                .trim_end_matches(".whl")
                .split('_')
                .collect();
            ensure!(
                platform.len() == 4 && platform[0] == "macosx" && platform[3] == "arm64",
                "{package} wheel must target macOS arm64"
            );
            let major: u32 = platform[1].parse().context("Invalid wheel macOS version")?;
            let minor: u32 = platform[2]
                .parse()
                .context("Invalid wheel macOS minor version")?;
            ensure!(
                minimum_macos >= (major, minor, 0),
                "Engine minimum-os is below the {package} wheel requirement"
            );
        }
        if let Some(torch) = &self.pytorch {
            for version in [&torch.torch, &torch.torchvision, &torch.torchaudio] {
                ensure!(
                    !version.is_empty()
                        && version.len() <= 64
                        && version.as_bytes()[0].is_ascii_digit()
                        && version
                            .bytes()
                            .all(|c| c.is_ascii_alphanumeric()
                                || matches!(c, b'.' | b'+' | b'_' | b'-')),
                    "PyTorch overrides must be exact versions, not requirements or source URLs"
                );
            }
        }
        Ok(())
    }

    fn install_settings(&self, parent: &mut toml::Value) -> Result<()> {
        let sources = &parent["tool"]["cook"]["sources"];
        let dependencies: Vec<toml::Value> = [("vllm", &self.vllm), ("vllm-metal", &self.metal)]
            .into_iter()
            .map(|(name, artifact)| {
                format!(
                    "{name} @ {}/v{}/{}#sha256={}",
                    sources[name].as_str().unwrap(),
                    artifact.version,
                    artifact.wheel.replace('+', "%2B"),
                    artifact.sha256
                )
                .into()
            })
            .collect();
        parent["project"].as_table_mut().unwrap().insert(
            "requires-python".into(),
            format!("=={}.*", self.python).into(),
        );
        parent["project"]
            .as_table_mut()
            .unwrap()
            .insert("dependencies".into(), dependencies.into());
        let uv = parent["tool"]["uv"].as_table_mut().unwrap();
        if self.exclude_triton {
            uv.insert(
                "exclude-dependencies".into(),
                vec![toml::Value::from("triton")].into(),
            );
        }
        if let Some(torch) = &self.pytorch {
            let pins: Vec<toml::Value> = [
                ("torch", &torch.torch),
                ("torchvision", &torch.torchvision),
                ("torchaudio", &torch.torchaudio),
            ]
            .into_iter()
            .map(|(name, version)| format!("{name}=={version}").into())
            .collect();
            uv.insert("override-dependencies".into(), pins.into());
            if let PytorchIndex::NightlyCpu = torch.index {
                let index = toml::toml! { name = "pytorch-nightly" url = "https://download.pytorch.org/whl/nightly/cpu" explicit = true };
                uv.get_mut("index")
                    .unwrap()
                    .as_array_mut()
                    .unwrap()
                    .insert(0, index.into());
                let mut packages = toml::Table::new();
                for name in ["torch", "torchvision", "torchaudio"] {
                    packages.insert(
                        name.into(),
                        toml::toml! { index = "pytorch-nightly" }.into(),
                    );
                }
                uv.insert("sources".into(), packages.into());
            }
        }
        Ok(())
    }
}

impl Server {
    fn validate(&self) -> Result<()> {
        ensure!(
            self.max_model_len
                .is_none_or(|value| (1..=262144).contains(&value)),
            "max-model-len must be between 1 and 262144"
        );
        ensure!(
            (1..=128).contains(&self.max_num_seqs),
            "max-num-seqs must be between 1 and 128"
        );
        ensure!(
            self.gpu_memory_utilization
                .is_none_or(|value| value.is_finite() && value > 0.0 && value <= 0.9),
            "gpu-memory-utilization must be greater than zero and at most 0.9"
        );
        ensure!(
            (1..=1800).contains(&self.startup_timeout_secs),
            "startup-timeout-secs must be between 1 and 1800"
        );
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exact_wheels_match_latest_and_cannot_be_mixed_with_the_selector() -> Result<()> {
        let mut parent: toml::Value = toml::from_str(ENGINE)?;
        let mut pins = take_settings(&mut parent, "runtime")?;
        let resolve = |parent, runtime| VllmMetal::resolve(parent, runtime, toml::Table::new());
        let latest = resolve(None, toml::toml! { vllm-metal = "latest" })?;
        // Fully pinned recipes are self-contained, even with an engine
        // cookbook that has no default wheel selection.
        let no_default = toml::to_string(&parent)?;
        let pinned = resolve(Some(no_default.clone()), pins.clone())?;
        assert_eq!(latest.project, pinned.project);
        assert!(resolve(Some(no_default), toml::Table::new()).is_err());
        pins.insert("vllm-metal".into(), "latest".into());
        assert!(resolve(None, pins).is_err());
        let bad = ENGINE.replace("cp312-cp312", "cp313-cp313");
        assert!(resolve(Some(bad), toml::Table::new()).is_err());
        Ok(())
    }

    #[test]
    fn wheel_must_fit_the_parent_platform_even_at_minor_versions() {
        let mut parent: toml::Value = toml::from_str(ENGINE).unwrap();
        let runtime = parent["tool"]["cook"]["runtime"].as_table_mut().unwrap();
        let wheel = &mut runtime["vllm-metal"]["wheel"];
        *wheel = wheel.as_str().unwrap().replace("15_0", "15_1").into();
        let error = VllmMetal::resolve(None, runtime.clone(), toml::Table::new())
            .err()
            .unwrap();
        assert!(error.to_string().contains("minimum-os"));
    }

    #[test]
    fn server_defaults_and_overrides_have_the_same_runtime() {
        let child: toml::Table =
            toml::from_str(include_str!("../../../cookbooks/models/lfm3/lfm3.toml")).unwrap();
        let runtime = child["runtime"].as_table().unwrap().clone();
        let server = child["server"].as_table().unwrap().clone();
        let bundled = VllmMetal::resolve(None, runtime.clone(), server.clone()).unwrap();
        assert_eq!(bundled.server.startup_timeout_secs, 1800);
        assert_eq!(bundled.server.max_num_seqs, 1);
        assert!(matches!(bundled.server.dtype, Dtype::Auto));

        let defaults = format!("{ENGINE}\n[tool.cook.server]\nstartup-timeout-secs = 120\n");
        let parent =
            VllmMetal::resolve(Some(defaults.clone()), runtime.clone(), server.clone()).unwrap();
        assert_eq!(parent.server.startup_timeout_secs, 120);
        assert_eq!(parent.server.max_num_seqs, 1);
        assert!(matches!(parent.server.dtype, Dtype::Auto));
        assert_eq!(parent.project, bundled.project);

        let mut overrides = server;
        overrides.insert("startup-timeout-secs".into(), 60.into());
        overrides.insert("max-num-seqs".into(), 4.into());
        overrides.insert("dtype".into(), "float16".into());
        let tuned = VllmMetal::resolve(Some(defaults), runtime, overrides).unwrap();
        assert_eq!(tuned.server.startup_timeout_secs, 60);
        assert_eq!(tuned.server.max_num_seqs, 4);
        assert!(matches!(tuned.server.dtype, Dtype::Float16));
        assert_eq!(tuned.project, bundled.project);
    }
}
