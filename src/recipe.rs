use std::{
    fmt,
    path::{Path, PathBuf},
    str::FromStr,
};

use anyhow::{Context, Result, bail, ensure};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::{
    engines::{self, Engine},
    requirements::Requirements,
    security,
};

const LFM3: &str = include_str!("../cookbooks/models/lfm3/lfm3.toml");
const BUNDLED: &[(&str, &str)] = &[
    (ModelName::LFM3, LFM3),
    (
        "qwen3",
        include_str!("../cookbooks/models/qwen3/qwen3.toml"),
    ),
    (
        "qwen4-splash",
        include_str!("../cookbooks/models/qwen4/qwen4-splash.toml"),
    ),
    (
        "qwen4-mlx",
        include_str!("../cookbooks/models/qwen4/qwen4-mlx.toml"),
    ),
    (
        "qwen4-litert-q2",
        include_str!("../cookbooks/models/qwen4/qwen4-litert-q2.toml"),
    ),
    (
        "qwen4-litert-q3",
        include_str!("../cookbooks/models/qwen4/qwen4-litert-q3.toml"),
    ),
    (
        "qwen4-basalt",
        include_str!("../cookbooks/models/qwen4/qwen4-basalt.toml"),
    ),
];
const MODEL_DIR: &str = "cookbooks/models";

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

    pub fn default_recipe(&self) -> &str {
        match self.as_str() {
            "qwen4" => "qwen4-splash",
            id => id,
        }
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
            || name == "controller"
            || engines::reserved_name(&name)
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

pub const SHORT_VERSION: usize = 12;

/// A bare name always goes through normal resolution. Never let a file
/// in the working directory silently shadow a registry name.
#[derive(Clone, Debug)]
pub(crate) enum UpTarget {
    Named(Selection),
    File(PathBuf),
}

fn file_argument(value: &str) -> bool {
    value.contains('/') || value.ends_with(".toml")
}

impl FromStr for UpTarget {
    type Err = String;

    fn from_str(value: &str) -> Result<Self, String> {
        if !file_argument(value) {
            return value.parse().map(Self::Named);
        }
        let path = if let Some(relative) = value.strip_prefix("~/") {
            PathBuf::from(std::env::var_os("HOME").ok_or("HOME is not set")?)
                .join(relative.trim_start_matches('/'))
        } else {
            PathBuf::from(value)
        };
        Ok(Self::File(path))
    }
}

/// A pin constrains selection. It never becomes part of a worker or file name.
#[derive(Clone, Debug)]
pub(crate) struct Selection {
    name: ModelName,
    pin: Option<String>,
}

impl FromStr for Selection {
    type Err = String;

    fn from_str(value: &str) -> Result<Self, String> {
        if file_argument(value) {
            return Err("Use 'cook up <path>' to run a local cookbook directly".into());
        }
        let Some((name, pin)) = value.split_once('@') else {
            return Ok(Self {
                name: value.parse()?,
                pin: None,
            });
        };
        let hex = pin.strip_prefix("sha256:").unwrap_or(pin);
        if !(SHORT_VERSION..=64).contains(&hex.len())
            || !hex
                .bytes()
                .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
        {
            return Err(format!(
                "Expected {SHORT_VERSION} to 64 lowercase hexadecimal digits for the recipe version"
            ));
        }
        Ok(Self {
            name: name.parse()?,
            pin: Some(hex.into()),
        })
    }
}

impl Selection {
    pub fn pin(&self) -> Option<&str> {
        self.pin.as_deref()
    }

    pub fn name(&self) -> &ModelName {
        &self.name
    }

    pub fn load(&self, bundle: &crate::registry::Bundle) -> Result<Recipe> {
        let recipe = bundle.resolve(&self.name)?;
        if let Some(pin) = &self.pin {
            ensure!(
                recipe.version.starts_with(&format!("sha256:{pin}")),
                "Recipe version mismatch for {}. Requested {pin}, found {}",
                self.name,
                recipe.version
            );
        }
        Ok(recipe)
    }
}

// The fixed-size binary digests are always ordered model first, engine second.
// Hash the original bytes, including comments, whitespace and line endings.
fn version(model: &str, engine: &str) -> String {
    let digest = Sha256::new()
        .chain_update(Sha256::digest(model.as_bytes()))
        .chain_update(Sha256::digest(engine.as_bytes()))
        .finalize();
    format!("sha256:{digest:x}")
}

pub(crate) struct Recipe {
    pub name: ModelName,
    pub id: String,
    pub version: String,
    pub custom_source: bool,
    pub model: Model,
    pub draft: Option<Source>,
    pub engine: Box<dyn Engine>,
    pub requirements: Requirements,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ModelRecipe {
    extends: String,
    #[serde(default)]
    requirements: Requirements,
    model: Model,
    draft: Option<Source>,
    #[serde(default)]
    runtime: toml::Table,
    #[serde(default)]
    server: toml::Table,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Model {
    #[serde(flatten)]
    pub source: Source,
    #[serde(default)]
    pub metadata: ModelMetadata,
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub(crate) struct Source {
    pub id: String,
    pub revision: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub file: Option<String>,
}

impl Source {
    pub fn selected_files(&self) -> Result<Option<Vec<String>>> {
        match self.file.as_deref() {
            None => Ok(None),
            Some(file) if file.ends_with(".basalt") || file.ends_with(".litertlm") => {
                ensure!(
                    crate::artifacts::safe_name(file)
                        && file.as_bytes()[0].is_ascii_alphanumeric()
                        && !file.contains(".."),
                    "Expected a single model filename in the repository root"
                );
                Ok(Some(vec![file.to_owned()]))
            }
            Some(file) => Ok(Some(crate::gguf::files(file)?)),
        }
    }

    // Different quantizations in a single commit need independent locks,
    // completion manifests and removal lifetimes.
    pub fn snapshot_dir(&self) -> String {
        match &self.file {
            // '+' is forbidden in model.file, so different directories cannot collide.
            Some(file) => format!("{}-{}", self.revision, file.replace('/', "+")),
            None => self.revision.clone(),
        }
    }

    pub fn path(&self, home: &Path) -> std::path::PathBuf {
        home.join("models").join(&self.id).join(self.snapshot_dir())
    }

    // Removal must also preserve references on case-insensitive volumes.
    pub fn shares_snapshot(&self, other: &Self) -> bool {
        self.id.eq_ignore_ascii_case(&other.id)
            && self.revision.eq_ignore_ascii_case(&other.revision)
            && match (&self.file, &other.file) {
                (Some(left), Some(right)) => left.eq_ignore_ascii_case(right),
                (None, None) => true,
                _ => false,
            }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Role {
    Main,
    Draft,
}

#[derive(Clone, Debug, Default, Deserialize)]
#[serde(default, rename_all = "kebab-case", deny_unknown_fields)]
pub(crate) struct ModelMetadata {
    pub display_name: Option<String>,
    pub parameter_size: Option<String>,
    pub quantization: Option<String>,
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

pub(crate) fn local_override(
    home: &Path,
    directory: &str,
    filename: &str,
) -> Result<Option<String>> {
    // Older Cook homes stored both kinds of recipe in one flat directory.
    for dir in [directory, "cookbook"] {
        if let Some(contents) = security::read(&home.join(dir).join(filename))? {
            return Ok(Some(contents));
        }
    }
    Ok(None)
}

// A group may itself contain hyphens. Match at a separator, never by a
// partial prefix such as "qwen4" in "qwen40".
pub(crate) fn in_group(group: &str, recipe: &str) -> bool {
    recipe == group
        || recipe
            .strip_prefix(group)
            .and_then(|suffix| suffix.strip_prefix('-'))
            .is_some_and(|variant| !variant.is_empty())
}

fn local_recipes(home: &Path) -> Result<Vec<(String, String)>> {
    let root = home.join(MODEL_DIR);
    let mut recipes = Vec::new();
    if security::open_dir(&root)?.is_none() {
        return Ok(recipes);
    }
    for entry in std::fs::read_dir(&root)? {
        let entry = entry?;
        let Ok(group) = entry.file_name().into_string() else {
            continue;
        };
        if group.parse::<ModelName>().is_err() || entry.file_type()?.is_file() {
            continue;
        }
        if security::open_dir(&entry.path())?.is_none() {
            continue;
        }
        for file in std::fs::read_dir(entry.path())? {
            let file = file?;
            if let Some(id) = file
                .file_name()
                .to_str()
                .and_then(|name| name.strip_suffix(".toml"))
                && id.parse::<ModelName>().is_ok()
                && in_group(&group, id)
            {
                recipes.push((group.clone(), id.to_owned()));
            }
        }
    }
    Ok(recipes)
}

enum Parent<'a> {
    Local(&'a Path),
    Supplied(&'a str),
}

/// Exact TOML bytes for the controller. A local file never needs a
/// registry revision, a persistent override, or access to the CLI's cwd.
#[derive(Clone, Serialize, Deserialize)]
#[serde(untagged, deny_unknown_fields)]
pub(crate) enum RecipeInput {
    Registry(Box<crate::registry::Bundle>),
    File {
        model_toml: String,
        engine_toml: String,
    },
}

impl RecipeInput {
    pub fn read(path: &Path) -> Result<(ModelName, Self)> {
        let filename = path
            .file_name()
            .and_then(|v| v.to_str())
            .context("Expected a model cookbook filename")?;
        let name = filename
            .strip_suffix(".toml")
            .unwrap_or(filename)
            .parse::<ModelName>()
            .map_err(anyhow::Error::msg)?;
        let model_toml = security::read(path)?
            .with_context(|| format!("Cookbook not found: {}", path.display()))?;
        let model: ModelRecipe = toml::from_str(&model_toml)
            .with_context(|| format!("Invalid cookbook {}", path.display()))?;
        // Approve the filename before using it as a path. A checked-out
        // models/<group>/... can supply its own matching engines/ parent.
        let bundled = engines::definition(&model.extends)?;
        let engines = std::path::absolute(path)?
            .parent()
            .and_then(Path::parent)
            .filter(|dir| dir.ends_with("models"))
            .and_then(Path::parent)
            .map(|root| root.join("engines").join(&model.extends));
        let engine_toml = match engines {
            Some(parent) => security::read(&parent)?,
            None => None,
        }
        .unwrap_or_else(|| bundled.to_owned());
        Ok((
            name,
            Self::File {
                model_toml,
                engine_toml,
            },
        ))
    }

    pub fn resolve(&self, name: &ModelName) -> Result<Recipe> {
        match self {
            Self::Registry(bundle) => bundle.resolve(name),
            Self::File {
                model_toml,
                engine_toml,
            } => Recipe::parse(
                name,
                name.as_str(),
                model_toml,
                Parent::Supplied(engine_toml),
            ),
        }
    }
}

impl Recipe {
    pub fn from_registry(
        name: &ModelName,
        group: &str,
        id: &str,
        model: &str,
        engine: &str,
    ) -> Result<Self> {
        ensure!(
            in_group(group, id),
            "Recipe {id} does not belong to {group}"
        );
        Self::parse(name, id, model, Parent::Supplied(engine))
    }

    pub fn check_platform(&self) -> Result<()> {
        self.engine
            .target()
            .check(self.engine.name(), &self.requirements)
    }

    pub fn load(home: &Path, name: &ModelName) -> Result<Self> {
        let local = local_recipes(home)?;
        // Keep the requested name for the API, history and worker lifecycle.
        let id = if local.iter().any(|(_, id)| id == name.as_str()) {
            name.as_str()
        } else {
            name.default_recipe()
        };
        let filename = format!("{id}.toml");
        let mut groups = local.iter().filter(|(_, recipe)| recipe == id);
        let group = groups.next().map_or(id, |(group, _)| group.as_str());
        ensure!(
            groups.next().is_none(),
            "Multiple model directories contain {filename}"
        );
        let directory = format!("{MODEL_DIR}/{group}");
        let bundled = BUNDLED.iter().find(|(stem, _)| *stem == id);
        let contents = match local_override(home, &directory, &filename)? {
            Some(contents) => contents,
            None if let Some((_, contents)) = bundled => (*contents).into(),
            None => {
                let names = BUNDLED
                    .iter()
                    .map(|(id, _)| *id)
                    .chain(["qwen4"])
                    .chain(local.iter().map(|(_, id)| id.as_str()));
                let hint = name.suggestion(names).unwrap_or_else(|| {
                    let group = id.split_once('-').map_or(id, |(prefix, _)| prefix);
                    let path = home.join(MODEL_DIR).join(group).join(filename);
                    format!("Expected {}", path.display())
                });
                bail!("no recipe for \"{name}\". {hint}");
            }
        };
        Self::parse(name, id, &contents, Parent::Local(home))
    }

    fn parse(name: &ModelName, id: &str, contents: &str, origin: Parent<'_>) -> Result<Self> {
        let child: ModelRecipe =
            toml::from_str(contents).with_context(|| format!("Invalid {id}.toml"))?;

        child.model.source.validate()?;
        child.model.metadata.validate()?;
        if let Some(draft) = &child.draft {
            draft.validate()?;
            ensure!(draft.file.is_none(), "Draft models do not accept a file");
            ensure!(
                draft != &child.model.source,
                "Main and draft models must differ"
            );
        }
        let bundled = engines::definition(&child.extends)?;
        let parent = match origin {
            Parent::Local(home) => local_override(home, "cookbooks/engines", &child.extends)?,
            Parent::Supplied(text) => Some(text.to_owned()),
        };
        let version = version(contents, parent.as_deref().unwrap_or(bundled));
        let engine = engines::resolve(
            parent,
            &child.extends,
            child.runtime,
            child.server,
            &child.model.source,
            child.draft.as_ref(),
        )?;
        let requirements = child.requirements.resolve(
            engine.target(),
            child.model.metadata.limits.context,
            engine.context_length(),
        )?;
        Ok(Self {
            requirements,
            name: name.clone(),
            id: id.to_owned(),
            version,
            custom_source: matches!(origin, Parent::Supplied(_)),
            model: child.model,
            draft: child.draft,
            engine,
        })
    }
}

impl Source {
    pub(crate) fn validate(&self) -> Result<()> {
        let Self { id, revision, .. } = self;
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
        self.selected_files()?;
        Ok(())
    }
}

impl ModelMetadata {
    fn validate(&self) -> Result<()> {
        for value in [
            &self.display_name,
            &self.parameter_size,
            &self.quantization,
            &self.family,
            &self.lab,
            &self.license,
        ]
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

pub(crate) fn valid_text(value: &str) -> bool {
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{engines::Launch, runtime::Environment};

    const ENGINE: &str = include_str!("../cookbooks/engines/vllm-metal.toml");
    const ENGINE_FILE: &str = "vllm-metal.toml";
    const ENGINE_DIR: &str = "cookbooks/engines";

    #[test]
    fn latest_omitted_and_exact_releases_share_the_same_installation() -> Result<()> {
        let home = tempfile::tempdir()?;
        let mut runtimes = std::collections::HashMap::new();
        let unsloth = include_str!("../cookbooks/models/qwen4/qwen4-unsloth.toml");
        for &(id, text) in BUNDLED.iter().chain(&[("qwen4-unsloth", unsloth)]) {
            let name = id.parse().unwrap();
            let load = |model: &str| Recipe::parse(&name, id, model, Parent::Local(home.path()));
            let selected = load(text)?;
            let engine = selected.engine.name();
            let release = selected.engine.version();
            assert_ne!(release, "latest");
            let mut child: toml::Table = toml::from_str(text)?;
            let key = engine.replace('.', "-");
            assert_eq!(child["runtime"][&key].as_str(), Some("latest"));
            child.remove("runtime");
            for variant in [toml::to_string(&child)?, text.replace("latest", release)] {
                let other = load(&variant)?;
                assert_ne!(selected.version, other.version);
                assert_eq!(other.engine.version(), release);
                assert_eq!(other.engine.project(), selected.engine.project());
            }
            assert!(load(&text.replace("latest", "not-reviewed")).is_err());
            let cache = selected.engine.project().cache_key();
            if let Some(earlier) = runtimes.insert(engine, cache.clone()) {
                assert_eq!(earlier, cache);
            }
        }
        Ok(())
    }

    fn arguments(recipe: &Recipe, home: &Path) -> Vec<String> {
        let runtime = Environment {
            directory: home.to_owned(),
            executable: home.join("python"),
        };
        let command = recipe
            .engine
            .command(Launch {
                recipe,
                socket: &home.join("engine.sock"),
                runtime: &runtime,
                snapshot: home,
                draft: None,
                key: "test",
            })
            .unwrap();
        command
            .as_std()
            .get_args()
            .map(|a| a.to_str().unwrap().to_owned())
            .collect()
    }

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
        assert_eq!(load().unwrap().engine.startup_timeout().as_secs(), 120);

        let models = root.join(MODEL_DIR).join("small");
        security::private_dir(&models).unwrap();
        let path = models.join("small.toml");
        security::write(
            &path,
            &LFM3.replace("max-model-len = 8192", "max-model-len = 4096"),
        )
        .unwrap();
        let mixed = load().unwrap();
        assert_eq!(mixed.engine.context_length(), Some(4096));
        assert_eq!(mixed.engine.startup_timeout().as_secs(), 120);

        let engines = root.join(ENGINE_DIR);
        security::private_dir(&engines).unwrap();
        security::write(&engines.join(ENGINE_FILE), ENGINE).unwrap();
        assert_eq!(load().unwrap().engine.startup_timeout().as_secs(), 1800);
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
        assert!(
            err.to_string()
                .contains("cookbooks/models/small/small.toml")
        );
    }

    #[test]
    fn pins_cannot_change_the_local_model_name_or_accept_partial_input() {
        for input in [
            "lfm3@",
            "lfm3@123456789ab",
            "lfm3@123456789abZ",
            "lfm3@123456789abc@def",
            "../evil@123456789abc",
        ] {
            assert!(input.parse::<Selection>().is_err(), "{input}");
        }
        assert!(
            format!("lfm3@{}", "1".repeat(65))
                .parse::<Selection>()
                .is_err()
        );
        assert!("lfm3@123456789abc".parse::<ModelName>().is_err());
    }

    #[test]
    fn cookbook_path_captures_both_files_before_the_controller_loads_them() {
        let root = tempfile::tempdir().unwrap();
        let models = root.path().join("models/my-model");
        let engines = root.path().join("engines");
        security::private_dir(&models).unwrap();
        security::private_dir(&engines).unwrap();
        let file = models.join("my-model-test.toml");
        security::write(&file, LFM3).unwrap();
        let (name, standalone) = RecipeInput::read(&file).unwrap();
        assert_eq!(name.as_str(), "my-model-test");
        assert_eq!(
            standalone.resolve(&name).unwrap().version,
            version(LFM3, ENGINE)
        );

        let parent = format!("# Draft engine\n{ENGINE}");
        security::write(&engines.join(ENGINE_FILE), &parent).unwrap();
        let (name, input) = RecipeInput::read(&file).unwrap();
        root.close().unwrap();
        let recipe = input.resolve(&name).unwrap();
        assert_eq!(recipe.id, "my-model-test");
        assert_eq!(recipe.version, version(LFM3, &parent));
    }

    #[test]
    fn version_matches_the_catalog_hash_contract() {
        let model = "extends = \"example.toml\"\n";
        let engine = "[tool.cook]\nengine = \"example\"\n";
        assert_eq!(
            version(model, engine),
            "sha256:03b545f652719edef9a9e10b7a3872bdadacf3d3c465e51e7e536c6b90ca4d57"
        );
        assert_ne!(version(model, engine), version(engine, model));
        assert_ne!(version(model, engine), version(model.trim(), engine));
    }

    #[test]
    fn effective_files_determine_versions_even_for_matching_settings() {
        let home = tempfile::tempdir().unwrap();
        let load = |id: &str| Recipe::load(home.path(), &id.parse().unwrap()).unwrap();
        let base = load("qwen4");
        assert_eq!(base.id, "qwen4-splash");
        assert_eq!(base.version, load("qwen4-splash").version);
        let mlx = load("qwen4-mlx");
        assert_ne!(base.version, mlx.version);
        let models = home.path().join(MODEL_DIR).join("qwen4");
        security::private_dir(&models).unwrap();
        let model = include_str!("../cookbooks/models/qwen4/qwen4-splash.toml");
        let engine = include_str!("../cookbooks/engines/splash.toml");
        let file = models.join("qwen4-splash.toml");
        security::write(&file, model).unwrap();
        assert_eq!(base.version, load("qwen4").version);
        let changed = format!("# revision note\n{model}");
        security::write(&file, &changed).unwrap();
        let child = load("qwen4").version;
        assert_ne!(base.version, child);
        let parents = home.path().join("cookbooks/engines");
        security::private_dir(&parents).unwrap();
        let parent = format!("{engine}\n");
        security::write(&parents.join("splash.toml"), &parent).unwrap();
        let both = load("qwen4").version;
        assert_eq!(both, version(&changed, &parent));
        assert_ne!(both, child);
        assert_eq!(mlx.version, load("qwen4-mlx").version);
        security::write(&file, model).unwrap();
        assert_ne!(base.version, load("qwen4").version);
        security::write(&parents.join("splash.toml"), engine).unwrap();
        assert_eq!(base.version, load("qwen4").version);
    }

    #[test]
    fn catalog_groups_match_recipe_ids_and_explicit_bundles() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join(MODEL_DIR);
        let mut seen = std::collections::BTreeSet::new();
        for group in std::fs::read_dir(root).unwrap() {
            let group = group.unwrap();
            if !group.file_type().unwrap().is_dir() {
                assert!(group.path().extension().is_none_or(|ext| ext != "toml"));
                continue;
            }
            let model = group.file_name().into_string().unwrap();
            model.parse::<ModelName>().unwrap();
            for file in std::fs::read_dir(group.path()).unwrap() {
                let path = file.unwrap().path();
                if path.extension().is_none_or(|ext| ext != "toml") {
                    continue;
                }
                let id = path.file_stem().unwrap().to_str().unwrap();
                id.parse::<ModelName>().unwrap();
                assert!(in_group(&model, id), "{}", path.display());
                assert!(seen.insert(id.to_owned()), "duplicate recipe {id}");
                if let Some((_, bundled)) = BUNDLED.iter().find(|(name, _)| *name == id) {
                    assert_eq!(*bundled, std::fs::read_to_string(path).unwrap());
                }
            }
        }
        assert!(BUNDLED.iter().all(|(id, _)| seen.contains(*id)));
    }

    #[test]
    fn qwen4_defaults_to_splash_and_uses_its_grouped_override() {
        let home = tempfile::tempdir().unwrap();
        let load = |id: &str| Recipe::load(home.path(), &id.parse().unwrap());
        let default = load("qwen4").unwrap();
        let splash = load("qwen4-splash").unwrap();
        assert_eq!(default.name.as_str(), "qwen4");
        assert_eq!(default.engine.name(), "splash");
        assert_eq!(default.model.source, splash.model.source);
        assert_eq!(default.draft, splash.draft);
        let missing = load("qwen4-unsloth").err().unwrap();
        assert!(missing.to_string().contains("qwen4/qwen4-unsloth.toml"));
        let group = home.path().join(MODEL_DIR).join("qwen4");
        security::private_dir(&group).unwrap();
        security::write(&group.join("qwen4-splash.toml"), "broken").unwrap();
        assert!(load("qwen4").is_err());
        assert!(load("qwen4-splash").is_err());
        assert!(load("qwen4-mlx").is_ok());
    }

    #[test]
    fn local_variants_require_a_unique_group_and_a_complete_prefix() {
        let home = tempfile::tempdir().unwrap();
        let load = |id: &str| Recipe::load(home.path(), &id.parse().unwrap());
        let root = home.path().join(MODEL_DIR);
        let group = root.join("custom-model");
        security::private_dir(&group).unwrap();
        security::write(&group.join("custom-model-fast.toml"), LFM3).unwrap();
        security::write(&group.join("custom-modelx.toml"), LFM3).unwrap();
        assert!(load("custom-model-fast").is_ok());
        assert!(load("custom-modelx").is_err());
        let err = load("custom-model-fats").err().unwrap();
        assert!(
            err.to_string()
                .contains("Did you mean \"custom-model-fast\"?")
        );
        security::private_dir(&root.join("custom")).unwrap();
        security::write(&root.join("custom/custom-model-fast.toml"), LFM3).unwrap();
        let err = load("custom-model-fast").err().unwrap();
        assert!(err.to_string().contains("Multiple model directories"));
    }

    #[test]
    fn recipes_declare_main_weight_quantization_before_download() {
        let home = tempfile::tempdir().unwrap();
        for (name, expected) in [
            ("lfm3", "4bit"),
            ("qwen3", "Q8_0"),
            ("qwen4", "4bit"),
            ("qwen4-splash", "4bit"),
            ("qwen4-mlx", "4bit"),
            ("qwen4-litert-q2", "Q2"),
            ("qwen4-litert-q3", "Q3"),
            ("qwen4-basalt", "NVFP4"),
        ] {
            let recipe = Recipe::load(home.path(), &name.parse().unwrap()).unwrap();
            assert_eq!(
                recipe.model.metadata.quantization.as_deref(),
                Some(expected)
            );
        }
    }

    #[test]
    fn cookbook_metadata_is_optional_and_does_not_change_installation_or_launch() {
        let home = tempfile::tempdir().unwrap();
        let baseline = Recipe::load(home.path(), &crate::ModelName::lfm3()).unwrap();
        security::private_dir(&home.path().join("cookbooks/models/lfm3")).unwrap();
        let path = home.path().join("cookbooks/models/lfm3/lfm3.toml");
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
        assert_eq!(changed.engine.project(), baseline.engine.project());
        assert_eq!(
            arguments(&changed, home.path()),
            arguments(&baseline, home.path())
        );
        cookbook["model"].as_table_mut().unwrap().remove("metadata");
        security::write(&path, &toml::to_string(&cookbook).unwrap()).unwrap();
        let missing = Recipe::load(home.path(), &crate::ModelName::lfm3()).unwrap();
        assert!(missing.model.metadata.display_name.is_none());
        assert!(missing.model.metadata.quantization.is_none());
        assert!(missing.model.metadata.capabilities.tools.is_none());
        assert!(missing.model.metadata.supported_apis.is_none());
    }

    #[test]
    fn malformed_metadata_and_execution_settings_are_rejected() {
        let home = tempfile::tempdir().unwrap();
        security::private_dir(&home.path().join("cookbooks/models/lfm3")).unwrap();
        let path = home.path().join("cookbooks/models/lfm3/lfm3.toml");
        let baseline: toml::Value = toml::from_str(LFM3).unwrap();
        let mut cases = Vec::new();
        for (field, value) in [
            ("command", "python untrusted.py".into()),
            ("display-name", "bad\nname".into()),
            ("parameter-size", " ".into()),
            ("parameter-size", "1B\n2B".into()),
            ("quantization", " ".into()),
            ("quantization", "4bit\n".into()),
            ("quantization", 4.into()),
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
