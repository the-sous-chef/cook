use std::path::{Path, PathBuf};

use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::security;

const ENGINE: &str = include_str!("../cookbook/vllm-metal.toml");
const LFM3: &str = include_str!("../cookbook/lfm3.toml");
pub(crate) const VLLM_MODULE: &str = "vllm.entrypoints.cli.main";
pub(crate) const VLLM_PLUGINS: &str = "metal,metal_model_metadata";

pub(crate) struct Recipe {
    project: String,
    pub model: Model,
    pub runtime: Runtime,
    pub server: Server,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ModelRecipe {
    extends: String,
    model: Model,
    runtime: Runtime,
    #[serde(default)]
    server: toml::Table,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Model {
    pub id: String,
    pub revision: String,
    #[serde(default)]
    pub metadata: ModelMetadata,
}

#[derive(Clone, Debug, Default, Deserialize)]
#[serde(default, rename_all = "kebab-case", deny_unknown_fields)]
pub(crate) struct ModelMetadata {
    pub display_name: Option<String>,
    pub family: Option<String>,
    pub lab: Option<String>,
    pub license: Option<String>,
    pub release_date: Option<String>,
    pub knowledge_cutoff: Option<String>,
    pub modalities: Modalities,
    pub capabilities: Capabilities,
    pub limits: DeclaredLimits,
    pub supported_apis: Option<Vec<Api>>,
}

#[derive(Clone, Debug, Default, Deserialize, PartialEq, Serialize)]
#[serde(default, deny_unknown_fields)]
pub(crate) struct Modalities {
    pub input: Option<Vec<String>>,
    pub output: Option<Vec<String>>,
}

#[derive(Clone, Debug, Default, Deserialize, PartialEq, Serialize)]
#[serde(default, deny_unknown_fields)]
pub(crate) struct Capabilities {
    pub tools: Option<bool>,
    #[serde(alias = "structured-output")]
    pub structured_output: Option<bool>,
    pub reasoning: Option<bool>,
    pub temperature: Option<bool>,
    #[serde(alias = "top-p")]
    pub top_p: Option<bool>,
    #[serde(alias = "top-k")]
    pub top_k: Option<bool>,
}

#[derive(Clone, Debug, Default, Deserialize)]
#[serde(default, rename_all = "kebab-case", deny_unknown_fields)]
pub(crate) struct DeclaredLimits {
    pub context: Option<u32>,
    pub input: Option<u32>,
    pub output: Option<u32>,
}

#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
#[serde(rename_all = "kebab-case")]
pub(crate) enum Api {
    Completions,
    ChatCompletions,
    Responses,
    Messages,
}

#[derive(Deserialize, Serialize)]
#[serde(rename_all = "kebab-case", deny_unknown_fields)]
pub(crate) struct Server {
    #[serde(default)]
    max_model_len: Option<u32>,
    #[serde(default)]
    max_num_seqs: Option<u32>,
    #[serde(default)]
    gpu_memory_utilization: Option<f64>,
    dtype: Dtype,
    #[serde(default)]
    thinking: Option<bool>,
    #[serde(default)]
    reasoning_parser: Option<ReasoningParser>,
    pub startup_timeout_secs: u64,
}

#[derive(Deserialize, Serialize)]
#[serde(rename_all = "lowercase")]
enum Dtype {
    Auto,
    Float16,
    Bfloat16,
}

#[derive(Deserialize, Serialize)]
enum ReasoningParser {
    #[serde(rename = "qwen3")]
    Qwen3,
}

#[derive(Deserialize)]
#[serde(rename_all = "kebab-case", deny_unknown_fields)]
pub(crate) struct Runtime {
    pub python: String,
    minimum_macos: u32,
    #[serde(default)]
    exclude_triton: bool,
    pub vllm: Wheel,
    #[serde(rename = "vllm-metal")]
    pub metal: Wheel,
    pytorch: Option<Pytorch>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Wheel {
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

fn without_server(mut document: toml::Value) -> toml::Value {
    document["tool"]["cook"]
        .as_table_mut()
        .unwrap()
        .remove("server");
    document
}

impl Recipe {
    pub fn context_length(&self) -> Option<u32> {
        self.server.max_model_len
    }

    pub fn load(home: &Path) -> Result<Self> {
        let trusted: toml::Value = toml::from_str(ENGINE)?;
        let parent_path = home.join("cookbook/vllm-metal.toml");
        let local_parent: toml::Value = match security::read(&parent_path)? {
            Some(contents) => toml::from_str(&contents).context("Invalid vllm-metal.toml")?,
            None => trusted.clone(),
        };
        // No arbitrary ancestry, executable, package, index, or build configuration.
        // A local parent can override defaults, but installation is reviewed code.
        let mut protected = local_parent.clone();
        if let Some(cook) = protected
            .get_mut("tool")
            .and_then(|tool| tool.get_mut("cook"))
            .and_then(toml::Value::as_table_mut)
        {
            cook.remove("server");
        }
        ensure!(
            protected == without_server(trusted.clone()),
            "vllm-metal.toml may only override [tool.cook.server]; engine sources and security settings are protected"
        );
        let mut parent = trusted;
        if let Some(settings) = local_parent["tool"]["cook"].get("server") {
            for (key, value) in settings
                .as_table()
                .context("Engine server defaults must be a table")?
            {
                parent["tool"]["cook"]["server"]
                    .as_table_mut()
                    .unwrap()
                    .insert(key.clone(), value.clone());
            }
        }

        let path = home.join("cookbook/lfm3.toml");
        let contents = security::read(&path)?.unwrap_or_else(|| LFM3.into());
        let child: ModelRecipe = toml::from_str(&contents).context("Invalid lfm3.toml")?;
        ensure!(
            child.extends == "vllm-metal.toml",
            "Only the reviewed parent vllm-metal.toml is supported"
        );

        let defaults = parent["tool"]["cook"]["server"]
            .as_table_mut()
            .context("Engine parent must define server defaults")?;
        for (key, value) in child.server {
            defaults.insert(key, value);
        }
        let server: Server = parent["tool"]["cook"]["server"]
            .clone()
            .try_into()
            .context("Invalid vLLM server settings")?;
        server.validate()?;
        child.model.validate()?;
        child.runtime.validate()?;

        child.runtime.install_settings(&mut parent)?;
        // Only validated runtime pins enter uv; model and server settings do not.
        parent["tool"].as_table_mut().unwrap().remove("cook");
        Ok(Self {
            project: toml::to_string_pretty(&parent)?,
            model: child.model,
            runtime: child.runtime,
            server,
        })
    }

    pub fn check_platform(&self) -> Result<()> {
        ensure!(
            cfg!(all(target_os = "macos", target_arch = "aarch64")),
            "vLLM-Metal requires Apple Silicon macOS"
        );
        let output = std::process::Command::new("/usr/bin/sw_vers")
            .arg("-productVersion")
            .output()?;
        ensure!(
            output.status.success(),
            "Cannot determine the macOS version"
        );
        let version = String::from_utf8(output.stdout)?;
        let major = version
            .trim()
            .split('.')
            .next()
            .unwrap_or("")
            .parse::<u32>()?;
        ensure!(
            major >= self.runtime.minimum_macos,
            "This recipe requires macOS {} or later",
            self.runtime.minimum_macos
        );
        Ok(())
    }

    pub fn runtime_dir(&self, home: &Path) -> PathBuf {
        let inputs = format!(
            "vllm-metal-private-api-v2\n{}\n{}\n{}",
            std::env::consts::OS,
            std::env::consts::ARCH,
            self.project
        );
        let digest = format!("{:x}", Sha256::digest(inputs.as_bytes()));
        home.join("runtimes")
            .join(format!("vllm-metal-{}", &digest[..16]))
    }

    pub fn project(&self) -> &str {
        &self.project
    }

    pub fn uv_config(&self) -> Result<String> {
        let project: toml::Value = toml::from_str(&self.project)?;
        let mut config = toml::Table::new();
        config.insert("index".into(), project["tool"]["uv"]["index"].clone());
        config.insert("index-strategy".into(), "first-index".into());
        Ok(toml::to_string_pretty(&config)?)
    }

    pub fn arguments(&self, socket: &Path, snapshot: &Path) -> Vec<String> {
        let mut args = vec![
            "-I".into(),
            "-m".into(),
            VLLM_MODULE.into(),
            "serve".into(),
            snapshot.to_string_lossy().into_owned(),
            "--tokenizer".into(),
            snapshot.to_string_lossy().into_owned(),
            "--served-model-name".into(),
            "lfm3".into(),
            "--uds".into(),
            socket.to_string_lossy().into_owned(),
            "--no-trust-remote-code".into(),
            "--load-format".into(),
            "safetensors".into(),
            "--language-model-only".into(),
            "--disable-fastapi-docs".into(),
            "--allowed-origins".into(),
            "[]".into(),
            "--dtype".into(),
            match self.server.dtype {
                Dtype::Auto => "auto",
                Dtype::Float16 => "float16",
                Dtype::Bfloat16 => "bfloat16",
            }
            .into(),
        ];
        for (flag, value) in [
            (
                "--max-model-len",
                self.server.max_model_len.map(|value| value.to_string()),
            ),
            (
                "--max-num-seqs",
                self.server.max_num_seqs.map(|value| value.to_string()),
            ),
            (
                "--gpu-memory-utilization",
                self.server
                    .gpu_memory_utilization
                    .map(|value| value.to_string()),
            ),
            (
                "--default-chat-template-kwargs",
                self.server
                    .thinking
                    .map(|value| format!(r#"{{"enable_thinking":{value}}}"#)),
            ),
        ] {
            if let Some(value) = value {
                args.extend([flag.into(), value]);
            }
        }
        if let Some(ReasoningParser::Qwen3) = self.server.reasoning_parser {
            args.extend(["--reasoning-parser".into(), "qwen3".into()]);
        }
        args
    }
}

impl Model {
    fn validate(&self) -> Result<()> {
        let parts: Vec<_> = self.id.split('/').collect();
        ensure!(
            parts.len() == 2
                && parts.iter().all(|part| {
                    !part.is_empty()
                        && part.len() <= 96
                        && part.as_bytes()[0].is_ascii_alphanumeric()
                        && part
                            .bytes()
                            .all(|c| c.is_ascii_alphanumeric() || matches!(c, b'-' | b'_' | b'.'))
                        && !part.contains("..")
                }),
            "Model must be a Hugging Face owner/repository ID, not a URL, path, or option"
        );
        ensure!(
            self.revision.len() == 40 && self.revision.bytes().all(|c| c.is_ascii_hexdigit()),
            "Model revision must be an immutable 40-character commit SHA"
        );
        self.metadata.validate()?;
        Ok(())
    }
}

impl ModelMetadata {
    fn validate(&self) -> Result<()> {
        for value in [&self.display_name, &self.family, &self.lab, &self.license]
            .into_iter()
            .flatten()
        {
            ensure!(
                valid_text(value),
                "Model metadata must be nonempty text of at most 256 bytes without control characters"
            );
        }
        for value in [&self.release_date, &self.knowledge_cutoff]
            .into_iter()
            .flatten()
        {
            ensure!(
                valid_date(value),
                "Model dates must be valid YYYY-MM-DD dates"
            );
        }
        for values in [&self.modalities.input, &self.modalities.output]
            .into_iter()
            .flatten()
        {
            ensure!(
                !values.is_empty()
                    && values.len() <= 32
                    && values.iter().all(|value| valid_text(value)),
                "Model modalities must contain 1–32 nonempty text values"
            );
        }
        ensure!(
            self.supported_apis.as_ref().is_none_or(|values| {
                !values.is_empty()
                    && values.len() <= 4
                    && values
                        .iter()
                        .enumerate()
                        .all(|(i, value)| !values[..i].contains(value))
            }),
            "supported-apis must be a nonempty list of distinct supported API names"
        );
        for value in [self.limits.context, self.limits.input, self.limits.output]
            .into_iter()
            .flatten()
        {
            ensure!(value > 0, "Model token limits must be positive");
        }
        for value in [self.limits.input, self.limits.output]
            .into_iter()
            .flatten()
        {
            ensure!(
                self.limits.context.is_none_or(|context| value <= context),
                "Model input/output limit exceeds the model context"
            );
        }
        Ok(())
    }
}

fn valid_text(value: &str) -> bool {
    !value.trim().is_empty() && value.len() <= 256 && !value.chars().any(char::is_control)
}

fn valid_date(value: &str) -> bool {
    let bytes = value.as_bytes();
    if bytes.len() != 10
        || bytes[4] != b'-'
        || bytes[7] != b'-'
        || !bytes
            .iter()
            .enumerate()
            .all(|(i, c)| i == 4 || i == 7 || c.is_ascii_digit())
    {
        return false;
    }
    let year: u32 = value[..4].parse().unwrap();
    let month: usize = value[5..7].parse().unwrap();
    let day: u32 = value[8..].parse().unwrap();
    let leap = year.is_multiple_of(4) && (!year.is_multiple_of(100) || year.is_multiple_of(400));
    let days = [
        0,
        31,
        if leap { 29 } else { 28 },
        31,
        30,
        31,
        30,
        31,
        31,
        30,
        31,
        30,
        31,
    ];
    year > 0 && month < days.len() && day > 0 && day <= days[month]
}

impl Runtime {
    fn validate(&self) -> Result<()> {
        ensure!(
            ["3.12", "3.13"].contains(&self.python.as_str()),
            "This handler supports Python 3.12 or 3.13"
        );
        ensure!(
            (11..=99).contains(&self.minimum_macos),
            "minimum-macos must be a macOS major version"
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
            let _: u32 = platform[2]
                .parse()
                .context("Invalid wheel macOS minor version")?;
            ensure!(
                self.minimum_macos >= major,
                "minimum-macos is below the {package} wheel requirement"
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
            self.max_num_seqs
                .is_none_or(|value| (1..=128).contains(&value)),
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
    fn cookbook_metadata_is_optional_and_does_not_change_installation_or_launch() {
        let home = tempfile::tempdir().unwrap();
        let baseline = Recipe::load(home.path()).unwrap();
        security::private_dir(&home.path().join("cookbook")).unwrap();
        let path = home.path().join("cookbook/lfm3.toml");
        let mut cookbook: toml::Value = toml::from_str(LFM3).unwrap();
        cookbook["model"]["metadata"]["display-name"] = "Locally named model".into();
        cookbook["model"]["metadata"]
            .as_table_mut()
            .unwrap()
            .insert("knowledge-cutoff".into(), "2024-02-29".into());
        security::write(&path, &toml::to_string(&cookbook).unwrap()).unwrap();
        let changed = Recipe::load(home.path()).unwrap();
        assert_eq!(
            changed.model.metadata.display_name.as_deref(),
            Some("Locally named model")
        );
        assert_eq!(
            changed.model.metadata.knowledge_cutoff.as_deref(),
            Some("2024-02-29")
        );
        assert_eq!(changed.project(), baseline.project());
        assert_eq!(
            changed.runtime_dir(home.path()),
            baseline.runtime_dir(home.path())
        );
        assert_eq!(
            changed.arguments(Path::new("/tmp/engine.sock"), Path::new("/tmp/model")),
            baseline.arguments(Path::new("/tmp/engine.sock"), Path::new("/tmp/model"))
        );
        cookbook["model"].as_table_mut().unwrap().remove("metadata");
        security::write(&path, &toml::to_string(&cookbook).unwrap()).unwrap();
        let missing = Recipe::load(home.path()).unwrap();
        assert!(missing.model.metadata.display_name.is_none());
        assert!(missing.model.metadata.capabilities.tools.is_none());
        assert!(missing.model.metadata.supported_apis.is_none());
    }

    #[test]
    fn malformed_metadata_and_execution_settings_are_rejected() {
        let home = tempfile::tempdir().unwrap();
        security::private_dir(&home.path().join("cookbook")).unwrap();
        let path = home.path().join("cookbook/lfm3.toml");
        let baseline: toml::Value = toml::from_str(LFM3).unwrap();
        let mut cases = Vec::new();
        for (field, value) in [
            ("command", "python untrusted.py".into()),
            ("display-name", "bad\nname".into()),
            ("license", "".into()),
            ("release-date", "2026-02-29".into()),
            ("knowledge-cutoff", "2026-13-01".into()),
            (
                "supported-apis",
                vec![toml::Value::from("arbitrary-endpoint")].into(),
            ),
            (
                "supported-apis",
                vec![toml::Value::from("messages"); 2].into(),
            ),
        ] {
            let mut invalid = baseline.clone();
            invalid["model"]["metadata"]
                .as_table_mut()
                .unwrap()
                .insert(field.into(), value);
            cases.push(invalid);
        }
        for (table, field, value) in [
            ("limits", "output", 0.into()),
            ("limits", "input", 262145.into()),
            ("capabilities", "tools", "yes".into()),
            ("capabilities", "module", "untrusted".into()),
            ("modalities", "input", vec![toml::Value::from("")].into()),
        ] {
            let mut invalid = baseline.clone();
            invalid["model"]["metadata"][table]
                .as_table_mut()
                .unwrap()
                .insert(field.into(), value);
            cases.push(invalid);
        }
        for invalid in cases {
            security::write(&path, &toml::to_string(&invalid).unwrap()).unwrap();
            assert!(Recipe::load(home.path()).is_err(), "{invalid}");
        }
    }
}
