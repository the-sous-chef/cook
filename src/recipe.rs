use std::{
    fmt,
    path::{Path, PathBuf},
    str::FromStr,
};

use anyhow::{Context, Result, bail, ensure};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::security;

const ENGINE: &str = include_str!("../cookbooks/engines/vllm-metal.toml");
const LFM3: &str = include_str!("../cookbooks/models/lfm3.toml");
const ENGINE_FILE: &str = "vllm-metal.toml";
const MODEL_DIR: &str = "cookbooks/models";
const ENGINE_DIR: &str = "cookbooks/engines";
pub(crate) const VLLM_MODULE: &str = "vllm.entrypoints.cli.main";
pub(crate) const VLLM_PLUGINS: &str = "metal,metal_model_metadata";

/// A local recipe stem, distinct from the upstream owner/repository ID.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(try_from = "String")]
pub(crate) struct ModelName(String);

impl ModelName {
    pub const LFM3: &str = "lfm3";

    pub fn lfm3() -> Self {
        Self(Self::LFM3.into())
    }

    pub fn as_str(&self) -> &str {
        &self.0
    }

    // Suggest only an unambiguous close match. Callers still fail the command.
    pub fn suggestion<'a>(&self, candidates: impl IntoIterator<Item = &'a str>) -> Option<String> {
        let limit = if self.0.len() >= 8 { 2 } else { 1 };
        let mut best = limit + 1;
        let mut found = None;
        for candidate in candidates {
            if self.0.len().abs_diff(candidate.len()) > limit {
                continue;
            }
            let distance = strsim::osa_distance(&self.0, candidate);
            if distance < best {
                best = distance;
                found = Some(candidate);
            } else if distance == best && found != Some(candidate) {
                found = None;
            }
        }
        found.map(|name| format!("Did you mean \"{name}\"?"))
    }
}

impl TryFrom<String> for ModelName {
    type Error = String;

    fn try_from(name: String) -> Result<Self, String> {
        // Names become filenames on a potentially case-insensitive volume.
        if name.len() > 128
            || !name
                .as_bytes()
                .first()
                .is_some_and(u8::is_ascii_alphanumeric)
            || !name
                .bytes()
                .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || b"-_.".contains(&c))
            || matches!(name.as_str(), "controller" | "vllm-metal")
        {
            return Err(format!("Invalid local model name: {name}"));
        }
        Ok(Self(name))
    }
}

impl FromStr for ModelName {
    type Err = String;

    fn from_str(name: &str) -> Result<Self, String> {
        name.to_owned().try_into()
    }
}

impl fmt::Display for ModelName {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

pub(crate) struct Recipe {
    pub name: ModelName,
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
#[serde(default, rename_all = "kebab-case", deny_unknown_fields)]
pub(crate) struct Server {
    max_model_len: Option<u32>,
    max_num_seqs: u32,
    gpu_memory_utilization: Option<f64>,
    dtype: Dtype,
    reasoning_parser: Option<ReasoningParser>,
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

fn take_server_settings(parent: &mut toml::Value) -> Result<toml::Table> {
    let settings = parent
        .get_mut("tool")
        .and_then(|tool| tool.get_mut("cook"))
        .and_then(toml::Value::as_table_mut)
        .and_then(|cook| cook.remove("server"));
    match settings {
        Some(toml::Value::Table(table)) => Ok(table),
        None => Ok(toml::Table::new()),
        Some(_) => bail!("Engine server defaults must be a table"),
    }
}

fn local_override(home: &Path, directory: &str, filename: &str) -> Result<Option<String>> {
    // Older Cook homes stored both kinds of recipe in one flat directory.
    for dir in [directory, "cookbook"] {
        if let Some(contents) = security::read(&home.join(dir).join(filename))? {
            return Ok(Some(contents));
        }
    }
    Ok(None)
}

impl Recipe {
    pub fn context_length(&self) -> Option<u32> {
        self.server.max_model_len
    }

    pub fn load(home: &Path, name: &ModelName) -> Result<Self> {
        let mut parent: toml::Value = toml::from_str(ENGINE)?;
        let mut settings = take_server_settings(&mut parent)?;
        if let Some(contents) = local_override(home, ENGINE_DIR, ENGINE_FILE)? {
            let mut local: toml::Value =
                toml::from_str(&contents).context("Invalid vllm-metal.toml")?;
            let overrides = take_server_settings(&mut local)?;
            ensure!(
                local == parent,
                "vllm-metal.toml may only override [tool.cook.server]; engine sources and security settings are protected"
            );
            settings.extend(overrides);
        }

        let filename = format!("{name}.toml");
        let contents = match local_override(home, MODEL_DIR, &filename)? {
            Some(contents) => contents,
            None if name.as_str() == ModelName::LFM3 => LFM3.into(),
            None => {
                let dir = home.join(MODEL_DIR);
                let mut names = vec![ModelName::lfm3()];
                if let Ok(files) = std::fs::read_dir(&dir) {
                    for file in files.flatten() {
                        if let Some(stem) = file
                            .file_name()
                            .to_str()
                            .and_then(|s| s.strip_suffix(".toml"))
                            && let Ok(candidate) = stem.parse::<ModelName>()
                        {
                            names.push(candidate);
                        }
                    }
                }
                let hint = name
                    .suggestion(names.iter().map(ModelName::as_str))
                    .unwrap_or_else(|| format!("Expected {}", dir.join(filename).display()));
                bail!("no recipe for \"{name}\". {hint}");
            }
        };
        let child: ModelRecipe =
            toml::from_str(&contents).with_context(|| format!("Invalid {name}.toml"))?;
        ensure!(
            child.extends == ENGINE_FILE,
            "Only the reviewed parent vllm-metal.toml is supported"
        );

        settings.extend(child.server);
        let server: Server = settings
            .try_into()
            .context("Invalid vLLM server settings")?;
        server.validate()?;
        child.model.validate()?;
        child.runtime.validate()?;

        child.runtime.install_settings(&mut parent)?;
        // Only validated runtime pins enter uv; model and server settings do not.
        parent["tool"].as_table_mut().unwrap().remove("cook");
        Ok(Self {
            name: name.clone(),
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
            self.name.to_string(),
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
            "--max-num-seqs".into(),
            self.server.max_num_seqs.to_string(),
        ];
        for (flag, value) in [
            (
                "--max-model-len",
                self.server.max_model_len.map(|value| value.to_string()),
            ),
            (
                "--gpu-memory-utilization",
                self.server
                    .gpu_memory_utilization
                    .map(|value| value.to_string()),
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
        Self::validate_source(&self.id, &self.revision)?;
        self.metadata.validate()
    }

    pub(crate) fn validate_source(id: &str, revision: &str) -> Result<()> {
        let parts: Vec<_> = id.split('/').collect();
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
            revision.len() == 40 && revision.bytes().all(|c| c.is_ascii_hexdigit()),
            "Model revision must be an immutable 40-character commit SHA"
        );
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
    fn model_and_engine_overrides_take_precedence_over_legacy_files_independently() {
        let home = tempfile::tempdir().unwrap();
        let root = home.path();
        let legacy = root.join("cookbook");
        security::private_dir(&legacy).unwrap();
        security::write(&legacy.join("small.toml"), LFM3).unwrap();
        security::write(
            &legacy.join(ENGINE_FILE),
            &format!("{ENGINE}\n[tool.cook.server]\nstartup-timeout-secs = 120\n"),
        )
        .unwrap();
        let name = "small".parse().unwrap();
        let load = || Recipe::load(root, &name);
        assert_eq!(load().unwrap().server.startup_timeout_secs, 120);

        let models = root.join(MODEL_DIR);
        security::private_dir(&models).unwrap();
        let path = models.join("small.toml");
        security::write(&path, &format!("{LFM3}\nmax-num-seqs = 4\n")).unwrap();
        let mixed = load().unwrap();
        assert_eq!(mixed.server.max_num_seqs, 4);
        assert_eq!(mixed.server.startup_timeout_secs, 120);

        let engines = root.join(ENGINE_DIR);
        security::private_dir(&engines).unwrap();
        security::write(&engines.join(ENGINE_FILE), ENGINE).unwrap();
        assert_eq!(load().unwrap().server.startup_timeout_secs, 1800);
        security::write(&path, "invalid recipe").unwrap();
        assert!(load().is_err());
    }

    #[test]
    fn model_and_engine_lookups_stay_in_their_own_directories() {
        let home = tempfile::tempdir().unwrap();
        let root = home.path();
        security::private_dir(&root.join(ENGINE_DIR)).unwrap();
        security::private_dir(&root.join(MODEL_DIR)).unwrap();
        security::write(&root.join(ENGINE_DIR).join("small.toml"), LFM3).unwrap();
        security::write(&root.join(MODEL_DIR).join(ENGINE_FILE), "invalid engine").unwrap();
        Recipe::load(root, &ModelName::lfm3()).unwrap();
        let err = Recipe::load(root, &"small".parse().unwrap()).err().unwrap();
        assert!(err.to_string().contains("cookbooks/models/small.toml"));
    }

    #[test]
    fn server_defaults_and_overrides_have_the_same_runtime() {
        let home = tempfile::tempdir().unwrap();
        let cookbooks = home.path().join("cookbooks");
        security::private_dir(&cookbooks.join("engines")).unwrap();
        security::private_dir(&cookbooks.join("models")).unwrap();
        let bundled = Recipe::load(home.path(), &crate::ModelName::lfm3()).unwrap();
        assert_eq!(bundled.server.startup_timeout_secs, 1800);
        assert_eq!(bundled.server.max_num_seqs, 1);
        assert!(matches!(bundled.server.dtype, Dtype::Auto));

        security::write(
            &cookbooks.join("engines/vllm-metal.toml"),
            &format!("{ENGINE}\n[tool.cook.server]\nstartup-timeout-secs = 120\n"),
        )
        .unwrap();
        let parent = Recipe::load(home.path(), &crate::ModelName::lfm3()).unwrap();
        assert_eq!(parent.server.startup_timeout_secs, 120);
        assert_eq!(parent.server.max_num_seqs, 1);
        assert!(matches!(parent.server.dtype, Dtype::Auto));
        assert_eq!(parent.project(), bundled.project());

        let mut child: toml::Value = toml::from_str(LFM3).unwrap();
        let server = child["server"].as_table_mut().unwrap();
        server.insert("startup-timeout-secs".into(), 60.into());
        server.insert("max-num-seqs".into(), 4.into());
        server.insert("dtype".into(), "float16".into());
        security::write(
            &cookbooks.join("models/lfm3.toml"),
            &toml::to_string(&child).unwrap(),
        )
        .unwrap();
        let recipe = Recipe::load(home.path(), &crate::ModelName::lfm3()).unwrap();
        assert_eq!(recipe.server.startup_timeout_secs, 60);
        assert_eq!(recipe.server.max_num_seqs, 4);
        assert!(matches!(recipe.server.dtype, Dtype::Float16));
        assert_eq!(recipe.project(), bundled.project());
    }

    #[test]
    fn cookbook_metadata_is_optional_and_does_not_change_installation_or_launch() {
        let home = tempfile::tempdir().unwrap();
        let baseline = Recipe::load(home.path(), &crate::ModelName::lfm3()).unwrap();
        security::private_dir(&home.path().join("cookbooks/models")).unwrap();
        let path = home.path().join("cookbooks/models/lfm3.toml");
        let mut cookbook: toml::Value = toml::from_str(LFM3).unwrap();
        cookbook["model"]["metadata"]["display-name"] = "Locally named model".into();
        cookbook["model"]["metadata"]
            .as_table_mut()
            .unwrap()
            .insert("knowledge-cutoff".into(), "2024-02-29".into());
        security::write(&path, &toml::to_string(&cookbook).unwrap()).unwrap();
        let changed = Recipe::load(home.path(), &crate::ModelName::lfm3()).unwrap();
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
        let missing = Recipe::load(home.path(), &crate::ModelName::lfm3()).unwrap();
        assert!(missing.model.metadata.display_name.is_none());
        assert!(missing.model.metadata.capabilities.tools.is_none());
        assert!(missing.model.metadata.supported_apis.is_none());
    }

    #[test]
    fn malformed_metadata_and_execution_settings_are_rejected() {
        let home = tempfile::tempdir().unwrap();
        security::private_dir(&home.path().join("cookbooks/models")).unwrap();
        let path = home.path().join("cookbooks/models/lfm3.toml");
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
            assert!(
                Recipe::load(home.path(), &crate::ModelName::lfm3()).is_err(),
                "{invalid}"
            );
        }
    }
}
