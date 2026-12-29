use std::{
    fs,
    path::{Path, PathBuf},
    sync::{Arc, Mutex, MutexGuard},
    time::{SystemTime, UNIX_EPOCH},
};

use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};

use crate::{
    artifacts, logs, preflight,
    recipe::{Api, Capabilities, Modalities, ModelName, Recipe, Source},
    runtime, security,
};

#[derive(Clone, Debug, Default, Deserialize, PartialEq, Serialize)]
#[serde(default, deny_unknown_fields)]
pub(crate) struct ModelRecord {
    pub name: String,
    pub created: u64,
    pub updated: u64,
    pub last_used: Option<u64>,
    pub source: Option<String>,
    pub revision: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub file: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub draft: Option<Source>,
    pub size_bytes: Option<u64>,
    pub parameter_size: Option<String>,
    pub recipe_id: Option<String>,
    pub recipe_version: Option<String>,
    pub custom_source: bool,
    pub recipe_quantization: Option<String>,
    pub target: Option<crate::requirements::Target>,
    pub requirements: Option<crate::requirements::Requirements>,
    pub context_length: Option<u32>,
    pub quantization: Option<Quantization>,
    pub engine: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub engine_version: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub runtime_key: Option<String>,
    pub display_name: Option<String>,
    pub family: Option<String>,
    pub lab: Option<String>,
    pub license: Option<String>,
    pub release_date: Option<String>,
    pub knowledge_cutoff: Option<String>,
    pub modalities: Modalities,
    pub capabilities: Capabilities,
    pub limits: TokenLimits,
    pub supported_apis: Option<Vec<Api>>,
}

impl ModelRecord {
    fn main_source(&self) -> Option<Source> {
        Some(Source {
            id: self.source.clone()?,
            revision: self.revision.clone()?,
            file: self.file.clone(),
        })
    }
}

#[derive(Clone, Debug, Default, Deserialize, PartialEq, Serialize)]
#[serde(default, deny_unknown_fields)]
pub(crate) struct TokenLimits {
    pub context: Option<u32>,
    pub model_context: Option<u32>,
    pub input: Option<u32>,
    pub output: Option<u32>,
}

#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Quantization {
    pub bits: Option<u32>,
    pub group_size: Option<u32>,
    pub method: Option<String>,
}

// These fields are live observations, never written to the saved catalog.
#[derive(Clone, Copy)]
pub(crate) enum ModelState<'a> {
    Starting,
    Ready {
        since: u64,
        busy: bool,
        version: &'a str,
    },
}

#[derive(Serialize)]
pub(crate) struct ModelDetails {
    #[serde(flatten)]
    model: ModelRecord,
    loaded: bool,
    status: &'static str,
    ready_at: Option<u64>,
    running_version: Option<String>,
}

#[derive(Deserialize)]
#[serde(untagged)]
enum Stored {
    Records(Vec<ModelRecord>),
    Names(Vec<String>),
}

/// Records are stored in most-recently-used order, with unused pulls at the end.
#[derive(Clone)]
pub(crate) struct History {
    path: PathBuf,
    records: Arc<Mutex<Vec<ModelRecord>>>,
    usage: Arc<Mutex<CacheUsage>>,
}

#[derive(Default)]
struct CacheUsage {
    active: Vec<ActiveFiles>,
    snapshots: Vec<Source>,
    runtimes: Vec<Runtime>,
}

impl CacheUsage {
    fn retire_runtime(&mut self, runtime: Runtime) {
        if !self.runtimes.contains(&runtime) {
            self.runtimes.push(runtime);
        }
    }
}

struct ActiveFiles {
    sources: Arc<[Source]>,
    runtime: String,
}

#[derive(PartialEq)]
struct Runtime {
    engine: String,
    key: String,
}

// Held from scheduling through process shutdown, including cancellation,
// eviction and failed starts. Never take the async jobs lock in Drop:
// the controller may be holding it while waiting for this worker to exit.
pub(crate) struct JobUse {
    history: History,
    sources: Arc<[Source]>,
}

impl Drop for JobUse {
    fn drop(&mut self) {
        let mut usage = self.history.usage.lock().unwrap();
        if let Some(index) = usage
            .active
            .iter()
            .position(|files| Arc::ptr_eq(&files.sources, &self.sources))
        {
            usage.active.swap_remove(index);
        }
        self.history.cleanup(usage);
    }
}

fn delete_staged(temporary: &Path) -> Result<()> {
    fs::remove_dir_all(temporary)
        .with_context(|| format!("Could not delete {}", temporary.display()))?;
    // Only prune empty repository and owner directories.
    for directory in temporary.ancestors().skip(1).take(2) {
        if fs::remove_dir(directory).is_err() {
            break;
        }
    }
    Ok(())
}

impl History {
    pub fn load(home: &Path) -> Result<Self> {
        let path = home.join("models.json");
        let (records, legacy) = match security::read(&path)? {
            Some(text) => match serde_json::from_str(&text).context("Invalid model catalog")? {
                Stored::Records(records) => (records, false),
                Stored::Names(names) => (
                    names
                        .into_iter()
                        .map(|name| ModelRecord {
                            name,
                            ..Default::default()
                        })
                        .collect(),
                    true,
                ),
            },
            None => (Vec::new(), false),
        };
        ensure!(records.len() <= 1024, "Model catalog is too large");
        for record in &records {
            ensure!(valid_name(&record.name), "Invalid model name in catalog");
        }
        let history = Self {
            path,
            records: Arc::new(Mutex::new(records)),
            usage: Arc::default(),
        };
        if legacy {
            history.refresh(home)?;
            history.save(&history.records.lock().unwrap())?;
        }
        Ok(history)
    }

    pub fn refresh(&self, home: &Path) -> Result<()> {
        // Refresh cookbook metadata for the cached revision, including older
        // catalogs. The controller calls this under its lifetime lock; ordinary
        // CLI listing must not write over a running controller's use history.
        // Bad/missing recipes and snapshots never prevent server startup.
        let records = self.records.lock().unwrap().clone();
        for record in records {
            // Never overwrite a custom recipe's recorded version with a
            // bundled recipe that happens to use the same weights.
            if record.custom_source {
                continue;
            }
            let Ok(name) = record.name.parse() else {
                continue;
            };
            let Ok(recipe) = Recipe::load(home, &name) else {
                continue;
            };
            let same_revision = record.source.is_none()
                || (record.main_source().as_ref() == Some(&recipe.model.source)
                    && record.draft == recipe.draft);
            let snapshot = recipe.model.source.path(home);
            if same_revision && let Ok(metadata) = snapshot_metadata(&recipe, &snapshot, home) {
                self.register(metadata)?;
            }
        }
        Ok(())
    }

    #[cfg(test)]
    fn names(&self) -> Vec<String> {
        self.records
            .lock()
            .unwrap()
            .iter()
            .map(|model| model.name.clone())
            .collect()
    }

    pub fn contains(&self, name: &ModelName) -> bool {
        self.records
            .lock()
            .unwrap()
            .iter()
            .any(|record| record.name == name.as_str())
    }

    pub fn installed(&self, recipe: &Recipe) -> bool {
        self.records.lock().unwrap().iter().any(|record| {
            record.name == recipe.name.as_str()
                && record.recipe_id.as_deref() == Some(&recipe.id)
                && record.recipe_version.as_deref() == Some(&recipe.version)
        })
    }

    pub fn details<'a>(
        &self,
        live: impl IntoIterator<Item = (&'a str, ModelState<'a>)>,
    ) -> Vec<ModelDetails> {
        let live: Vec<_> = live.into_iter().collect();
        self.records
            .lock()
            .unwrap()
            .iter()
            .cloned()
            .map(|model| {
                let state = live
                    .iter()
                    .find(|(name, _)| *name == model.name)
                    .map(|(_, state)| *state);
                let (status, ready_at, running_version) = match state {
                    None => ("stopped", None, None),
                    Some(ModelState::Starting) => ("starting", None, None),
                    Some(ModelState::Ready {
                        since,
                        busy,
                        version,
                    }) => (
                        if busy { "busy" } else { "idle" },
                        Some(since),
                        Some(version.to_owned()),
                    ),
                };
                ModelDetails {
                    model,
                    loaded: ready_at.is_some(),
                    status,
                    ready_at,
                    running_version,
                }
            })
            .collect()
    }

    pub fn openai_models(&self) -> serde_json::Value {
        let data: Vec<_> = self
            .records
            .lock()
            .unwrap()
            .iter()
            .map(openai_model)
            .collect();
        serde_json::json!({"object":"list", "data":data})
    }

    pub fn openai_model(&self, name: &str) -> Option<serde_json::Value> {
        self.records
            .lock()
            .unwrap()
            .iter()
            .find(|model| model.name == name)
            .map(openai_model)
    }

    pub fn pulled(&self, recipe: &Recipe, snapshot: &Path) -> Result<u64> {
        let metadata = snapshot_metadata(recipe, snapshot, self.path.parent().unwrap())?;
        let bytes = metadata.size_bytes.context("Unknown snapshot size")?;
        self.register(metadata)?;
        Ok(bytes)
    }

    pub fn track(&self, sources: Arc<[Source]>, runtime: String) -> JobUse {
        self.usage.lock().unwrap().active.push(ActiveFiles {
            sources: sources.clone(),
            runtime,
        });
        JobUse {
            history: self.clone(),
            sources,
        }
    }

    // Only consider the pair displaced by a committed unpinned update.
    // Pins, local runs and unrelated cache directories never trigger a sweep.
    pub fn retire(&self, previous: &Recipe) {
        let mut usage = self.usage.lock().unwrap();
        for source in std::iter::once(&previous.model.source).chain(&previous.draft) {
            if !usage
                .snapshots
                .iter()
                .any(|old| old.shares_snapshot(source))
            {
                usage.snapshots.push(source.clone());
            }
        }
        usage.retire_runtime(Runtime {
            engine: previous.engine.name().to_owned(),
            key: previous.engine.project().cache_key(),
        });
        self.cleanup(usage);
    }

    fn cleanup(&self, mut usage: MutexGuard<'_, CacheUsage>) {
        if usage.snapshots.is_empty() && usage.runtimes.is_empty() {
            return;
        }
        let home = self.path.parent().unwrap();
        let records = self.records.lock().unwrap();
        let CacheUsage {
            active,
            snapshots,
            runtimes,
        } = &mut *usage;
        snapshots.retain(|source| {
            // Recheck on every release. A second pull may have restored an
            // old revision, or another model may have adopted its draft.
            if records.iter().any(|record| {
                record
                    .main_source()
                    .iter()
                    .chain(&record.draft)
                    .any(|other| source.shares_snapshot(other))
            }) {
                return false;
            }
            if active
                .iter()
                .flat_map(|files| files.sources.iter())
                .any(|other| source.shares_snapshot(other))
            {
                return true;
            }
            let result = (|| -> Result<()> {
                let names = records.iter().map(|record| record.name.as_str());
                if !crate::registry::still_selected(home, names, |recipe| {
                    source.shares_snapshot(&recipe.model.source)
                        || recipe
                            .draft
                            .as_ref()
                            .is_some_and(|draft| source.shares_snapshot(draft))
                })? && let Some((_, temporary)) =
                    artifacts::stage_removal(home.to_owned(), source)?
                {
                    delete_staged(&temporary)?;
                }
                Ok(())
            })();
            if let Err(error) = result {
                logs::server(format_args!(
                    "Could not clean up replaced snapshot {}: {error:#}",
                    source.id
                ));
            }
            false
        });
        let mut staged = Vec::new();
        runtimes.retain(|runtime| {
            // A record without a cache key cannot rule out a shared install.
            if records.iter().any(|record| match &record.runtime_key {
                Some(key) => key == &runtime.key,
                None => record
                    .engine
                    .as_ref()
                    .is_none_or(|engine| engine == &runtime.engine),
            }) {
                return false;
            }
            if active.iter().any(|files| files.runtime == runtime.key) {
                return true;
            }
            let result = (|| -> Result<()> {
                let names = records.iter().map(|record| record.name.as_str());
                if !crate::registry::still_selected(home, names, |recipe| {
                    recipe.engine.project().cache_key() == runtime.key
                })? && let Some(path) = runtime::stage_removal(home, &runtime.key)?
                {
                    staged.push(path);
                }
                Ok(())
            })();
            if let Err(error) = result {
                logs::server(format_args!(
                    "Could not clean up runtime {}: {error:#}",
                    runtime.key
                ));
            }
            false
        });
        drop(records);
        drop(usage);
        for path in staged {
            if let Err(error) = fs::remove_dir_all(&path) {
                logs::server(format_args!("Could not delete {}: {error}", path.display()));
            }
        }
    }

    pub fn remove<'a>(
        &self,
        name: &ModelName,
        pending: Option<Vec<Source>>,
        active: impl IntoIterator<Item = &'a Source>,
    ) -> Result<String> {
        self.remove_entry(name, pending, active)
            .inspect_err(|error| {
                if error.is::<std::io::Error>() {
                    logs::Event::error("remove", "removal_failed")
                        .cause(error)
                        .record(self.path.parent().unwrap());
                }
            })
    }

    fn remove_entry<'a>(
        &self,
        name: &ModelName,
        pending: Option<Vec<Source>>,
        active: impl IntoIterator<Item = &'a Source>,
    ) -> Result<String> {
        let mut current = self.records.lock().unwrap();
        let mut records = current.clone();
        let mut snapshots = pending.unwrap_or_default();
        let mut runtime = None;
        if let Some(index) = records.iter().position(|m| m.name == name.as_str()) {
            let removed = records.remove(index);
            snapshots.extend(removed.main_source());
            snapshots.extend(removed.draft);
            if let (Some(engine), Some(key)) = (removed.engine, removed.runtime_key) {
                runtime = Some(Runtime { engine, key });
            }
        } else if snapshots.is_empty() {
            let hint = name
                .suggestion(records.iter().map(|record| record.name.as_str()))
                .unwrap_or_else(|| "Run 'cook models' to list local models".to_string());
            anyhow::bail!("model \"{name}\" not found. {hint}");
        }
        let home = self.path.parent().unwrap();
        let others: Vec<_> = records
            .iter()
            .flat_map(|m| m.main_source().into_iter().chain(m.draft.clone()))
            .chain(active.into_iter().cloned())
            .collect();
        let mut staged = Vec::new();
        let mut message = String::new();
        // Keep the main and draft snapshots in one catalog transaction.
        let result = (|| -> Result<()> {
            for source in snapshots {
                if others.iter().any(|other| source.shares_snapshot(other)) {
                    message = format!("Removed {name}. Kept model files shared with other models");
                } else if let Some(paths) = artifacts::stage_removal(home.to_owned(), &source)? {
                    staged.push(paths);
                }
            }
            if records != *current {
                self.save(&records)?;
            }
            Ok(())
        })();
        if let Err(error) = result {
            for (original, temporary) in staged.into_iter().rev() {
                fs::rename(&temporary, original).with_context(|| {
                    format!("Cannot restore snapshot from {}", temporary.display())
                })?;
            }
            return Err(error);
        }
        *current = records;
        drop(current);
        for (_, temporary) in staged {
            delete_staged(&temporary).with_context(|| format!("Removed {name} from catalog"))?;
        }
        if let Some(runtime) = runtime {
            let mut usage = self.usage.lock().unwrap();
            usage.retire_runtime(runtime);
            self.cleanup(usage);
        }
        logs::remove(home, name)?;
        Ok(message)
    }

    fn register(&self, metadata: ModelRecord) -> Result<()> {
        let mut current = self.records.lock().unwrap();
        let mut records = current.clone();
        if let Some(existing) = records.iter_mut().find(|model| model.name == metadata.name) {
            let created = if existing.created == 0 {
                metadata.created
            } else {
                existing.created
            };
            let mut updated = metadata.updated.max(existing.updated);
            if existing.source.is_some() && metadata_changed(existing, &metadata) {
                updated = updated.max(now());
            }
            *existing = ModelRecord {
                created,
                updated,
                last_used: existing.last_used,
                ..metadata
            };
        } else {
            records.push(metadata);
        }
        if records != *current {
            self.save(&records)?;
            *current = records;
        }
        Ok(())
    }

    pub fn used(&self, name: &str) -> Result<()> {
        let mut current = self.records.lock().unwrap();
        let index = current
            .iter()
            .position(|model| model.name == name)
            .context("Model is missing from catalog")?;
        let time = now();
        if index == 0 && current[index].last_used == Some(time) {
            return Ok(());
        }
        let mut records = current.clone();
        let mut record = records.remove(index);
        record.last_used = Some(time);
        records.insert(0, record);
        self.save(&records)?;
        *current = records;
        Ok(())
    }

    fn save(&self, records: &[ModelRecord]) -> Result<()> {
        let text = serde_json::to_string(records)?;
        ensure!(
            records.len() <= 1024 && text.len() <= 64 * 1024,
            "Model catalog is too large"
        );
        let temporary = self
            .path
            .with_file_name(format!(".models-{}.tmp", security::random_key()?));
        let result: Result<()> = (|| {
            security::write(&temporary, &text)?;
            fs::rename(&temporary, &self.path)?;
            Ok(())
        })();
        let _ = fs::remove_file(&temporary);
        result
    }
}

fn snapshot_metadata(recipe: &Recipe, snapshot: &Path, home: &Path) -> Result<ModelRecord> {
    let path = snapshot.join("complete.json");
    let mut size = artifacts::manifest_size(&recipe.model.source, &path)?;
    if let Some(draft) = &recipe.draft {
        size = size
            .checked_add(artifacts::manifest_size(
                draft,
                &draft.path(home).join("complete.json"),
            )?)
            .context("Model size overflow")?;
    }
    let metadata = fs::metadata(&path)?;
    let modified = metadata.modified()?;
    let created = seconds(metadata.created().unwrap_or(modified));
    let updated = seconds(modified).max(created);
    let declared = &recipe.model.metadata;
    let mut parameter_size = declared.parameter_size.clone();
    let file = recipe.model.source.file.as_deref();
    let (context, quantization) = if file.is_some_and(|f| f.ends_with(".litertlm")) {
        // LiteRT-LM mixes precisions. Keep the recipe's Q2/Q3 label separate
        // from quantization metadata inspected in other formats.
        (recipe.engine.context_length(), None)
    } else if let Some(file) = file.filter(|f| f.ends_with(".basalt")) {
        let quantization = crate::engines::basalt::inspect(&snapshot.join(file))?;
        (recipe.engine.context_length(), quantization)
    } else if let Some(files) = recipe.model.source.selected_files()? {
        let gguf = crate::gguf::inspect(snapshot, &files)?;
        parameter_size = parameter_size.or(gguf.parameter_size);
        (recipe.engine.context_length(), gguf.quantization)
    } else {
        let config: serde_json::Value =
            serde_json::from_str(&preflight::read_text(&snapshot.join("config.json"))?)?;
        let quantization = config
            .get("quantization")
            .or_else(|| config.get("quantization_config"))
            .filter(|value| value.is_object())
            .map(|value| Quantization {
                bits: number(value.get("bits")),
                group_size: number(value.get("group_size")),
                method: value
                    .get("mode")
                    .or_else(|| value.get("quant_method"))
                    .and_then(serde_json::Value::as_str)
                    .map(String::from),
            });
        let context = recipe
            .engine
            .context_length()
            .or_else(|| number(config.get("max_position_embeddings")));
        (context, quantization)
    };
    let effective_limit =
        |limit: Option<u32>| limit.map(|value| context.map_or(value, |context| value.min(context)));
    Ok(ModelRecord {
        name: recipe.name.to_string(),
        created,
        updated,
        last_used: None,
        source: Some(recipe.model.source.id.clone()),
        revision: Some(recipe.model.source.revision.clone()),
        file: recipe.model.source.file.clone(),
        draft: recipe.draft.clone(),
        size_bytes: Some(size),
        parameter_size,
        recipe_id: Some(recipe.id.clone()),
        recipe_version: Some(recipe.version.clone()),
        custom_source: recipe.custom_source,
        recipe_quantization: declared.quantization.clone(),
        target: Some(recipe.engine.target().clone()),
        requirements: Some(recipe.requirements.clone()),
        context_length: context,
        quantization,
        engine: Some(recipe.engine.name().into()),
        engine_version: Some(recipe.engine.version().to_owned()),
        runtime_key: Some(recipe.engine.project().cache_key()),
        display_name: declared.display_name.clone(),
        family: declared.family.clone(),
        lab: declared.lab.clone(),
        license: declared.license.clone(),
        release_date: declared.release_date.clone(),
        knowledge_cutoff: declared.knowledge_cutoff.clone(),
        modalities: declared.modalities.clone(),
        capabilities: declared.capabilities.clone(),
        limits: TokenLimits {
            context,
            model_context: declared.limits.context,
            input: effective_limit(declared.limits.input),
            output: effective_limit(declared.limits.output),
        },
        supported_apis: declared.supported_apis.clone(),
    })
}

fn metadata_changed(a: &ModelRecord, b: &ModelRecord) -> bool {
    a.source != b.source
        || a.revision != b.revision
        || a.file != b.file
        || a.draft != b.draft
        || a.size_bytes != b.size_bytes
        || a.parameter_size != b.parameter_size
        || a.recipe_id != b.recipe_id
        || a.recipe_version != b.recipe_version
        || a.custom_source != b.custom_source
        || a.recipe_quantization != b.recipe_quantization
        || a.requirements != b.requirements
        || a.target != b.target
        || a.context_length != b.context_length
        || a.quantization != b.quantization
        || a.engine != b.engine
        || a.engine_version != b.engine_version
        || a.runtime_key != b.runtime_key
        || a.display_name != b.display_name
        || a.family != b.family
        || a.lab != b.lab
        || a.license != b.license
        || a.release_date != b.release_date
        || a.knowledge_cutoff != b.knowledge_cutoff
        || a.modalities != b.modalities
        || a.capabilities != b.capabilities
        || a.limits != b.limits
        || a.supported_apis != b.supported_apis
}

fn openai_model(model: &ModelRecord) -> serde_json::Value {
    let owner = model
        .source
        .as_deref()
        .and_then(|source| source.split('/').next())
        .unwrap_or("cook");
    serde_json::json!({"id":model.name, "object":"model", "created":model.created, "owned_by":owner, "shutdown_date":null})
}

fn number(value: Option<&serde_json::Value>) -> Option<u32> {
    value
        .and_then(serde_json::Value::as_u64)
        .and_then(|number| u32::try_from(number).ok())
}

pub(crate) fn now() -> u64 {
    seconds(SystemTime::now())
}
fn seconds(time: SystemTime) -> u64 {
    time.duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs()
}

fn valid_name(name: &str) -> bool {
    !name.is_empty()
        && name.len() <= 128
        && name
            .bytes()
            .all(|c| c.is_ascii_alphanumeric() || b"-_.:/".contains(&c))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn snapshot(home: &Path) -> Recipe {
        let recipe = Recipe::load(home, &crate::ModelName::lfm3()).unwrap();
        security::write(&home.join("complete.json"), &serde_json::json!({"model":recipe.model.source.id,"revision":recipe.model.source.revision,"files":[{"name":"model.safetensors","size":123}]}).to_string()).unwrap();
        security::write(&home.join("config.json"), r#"{"model_type":"lfm3","max_position_embeddings":262144,"quantization":{"bits":4,"group_size":64,"mode":"affine"}}"#).unwrap();
        recipe
    }

    #[test]
    fn removal_keeps_other_references_and_restores_files_if_the_catalog_cannot_be_saved() {
        let home = tempfile::tempdir().unwrap();
        let root = home.path();
        let history = History::load(root).unwrap();
        let mut recipe = snapshot(root);
        let directory = root
            .join("models")
            .join(&recipe.model.source.id)
            .join(&recipe.model.source.revision);
        security::private_dir(&directory).unwrap();
        let weights = directory.join("model.safetensors");
        security::write(&weights, "weights").unwrap();
        for name in ["first", "second", "third"] {
            recipe.name = name.parse().unwrap();
            history.pulled(&recipe, root).unwrap();
        }
        history
            .remove(&"second".parse().unwrap(), None, [])
            .unwrap();
        assert_eq!(History::load(root).unwrap().names(), ["first", "third"]);
        history.remove(&"first".parse().unwrap(), None, []).unwrap();
        assert!(weights.exists());

        // Force the final atomic catalog rename to fail after staging the files.
        fs::remove_file(&history.path).unwrap();
        fs::create_dir(&history.path).unwrap();
        assert!(history.remove(&recipe.name, None, []).is_err());
        assert_eq!(history.names(), ["third"]);
        assert_eq!(fs::read_to_string(&weights).unwrap(), "weights");
        fs::remove_dir(&history.path).unwrap();
        history
            .remove(&recipe.name, None, [&recipe.model.source])
            .unwrap();
        assert!(weights.exists());
        assert!(History::load(root).unwrap().names().is_empty());
    }

    #[test]
    fn removal_rejects_unsafe_cache_paths_and_unexpected_files() {
        use std::os::unix::fs::symlink;

        let home = tempfile::tempdir().unwrap();
        let root = home.path();
        let catalog = root.join("models.json");
        let revision = "a".repeat(40);
        let model = ModelName::lfm3();
        let directory = root.join("outside/repo").join(&revision);
        security::private_dir(&directory).unwrap();
        let weights = directory.join("model.safetensors");
        security::write(&weights, "keep").unwrap();
        security::private_dir(&root.join("models")).unwrap();
        symlink(root.join("outside"), root.join("models/owner")).unwrap();
        for (source, rev) in [
            ("../outside/repo", &revision[..]),
            ("owner/repo", "../../outside"),
            ("owner/repo", &revision),
        ] {
            let text =
                serde_json::json!([{"name":"lfm3","source":source,"revision":rev}]).to_string();
            security::write(&catalog, &text).unwrap();
            assert!(
                History::load(root)
                    .unwrap()
                    .remove(&model, None, [])
                    .is_err()
            );
            assert_eq!(fs::read_to_string(&catalog).unwrap(), text);
            assert_eq!(fs::read_to_string(&weights).unwrap(), "keep");
        }
        fs::remove_file(root.join("models/owner")).unwrap();
        fs::rename(root.join("outside"), root.join("models/owner")).unwrap();
        let note = root
            .join("models/owner/repo")
            .join(revision)
            .join("notes.txt");
        security::write(&note, "keep").unwrap();
        assert!(
            History::load(root)
                .unwrap()
                .remove(&model, None, [])
                .is_err()
        );
        assert_eq!(fs::read_to_string(note).unwrap(), "keep");
    }

    #[test]
    fn metadata_ordering_and_last_use_survive_restart_without_changing_updated() {
        let home = tempfile::tempdir().unwrap();
        let mut recipe = snapshot(home.path());
        let history = History::load(home.path()).unwrap();
        recipe.name = "first".parse().unwrap();
        history.pulled(&recipe, home.path()).unwrap();
        recipe.name = "second".parse().unwrap();
        history.pulled(&recipe, home.path()).unwrap();
        history.used("second").unwrap();
        recipe.name = "first".parse().unwrap();
        history.pulled(&recipe, home.path()).unwrap();
        assert_eq!(history.names(), ["second", "first"]);
        let updated = history.records.lock().unwrap()[1].updated;
        history.used("first").unwrap();
        assert_eq!(history.names(), ["first", "second"]);
        let reloaded = History::load(home.path()).unwrap();
        assert_eq!(reloaded.names(), ["first", "second"]);
        let details = serde_json::to_value(reloaded.details([(
            "first",
            ModelState::Ready {
                since: 42,
                busy: false,
                version: &recipe.version,
            },
        )]))
        .unwrap();
        assert_eq!(details[0]["updated"], updated);
        assert!(details[0]["last_used"].is_number());
        assert_eq!(details[0]["size_bytes"], 123);
        assert_eq!(details[0]["context_length"], 8192);
        assert_eq!(details[0]["quantization"]["bits"], 4);
        assert_eq!(details[0]["engine"], "vllm-metal");
        assert_eq!(details[0]["loaded"], true);
        assert_eq!(details[1]["loaded"], false);
        let oai = reloaded.openai_models();
        assert_eq!(oai["object"], "list");
        assert_eq!(oai["data"][0]["owned_by"], "LiquidAI");
        assert_eq!(oai["data"][0].as_object().unwrap().len(), 5);
    }

    #[test]
    fn legacy_lfm3_catalog_is_enriched_from_the_existing_snapshot() {
        let home = tempfile::tempdir().unwrap();
        let recipe = Recipe::load(home.path(), &crate::ModelName::lfm3()).unwrap();
        let directory = home
            .path()
            .join("models")
            .join(&recipe.model.source.id)
            .join(&recipe.model.source.revision);
        security::private_dir(&directory).unwrap();
        snapshot(&directory);
        security::write(&home.path().join("models.json"), r#"["lfm3"]"#).unwrap();
        let history = History::load(home.path()).unwrap();
        let details = serde_json::to_value(history.details(None)).unwrap();
        assert_eq!(details[0]["name"], "lfm3");
        assert_eq!(details[0]["size_bytes"], 123);
        assert_eq!(details[0]["quantization"]["bits"], 4);
        assert_eq!(details[0]["loaded"], false);
        assert!(details[0]["created"].as_u64().unwrap() > 0);
        assert_eq!(History::load(home.path()).unwrap().names(), ["lfm3"]);
    }

    #[test]
    fn names_only_catalog_migrates_without_losing_order() {
        let home = tempfile::tempdir().unwrap();
        security::write(&home.path().join("models.json"), r#"["older","newer"]"#).unwrap();
        let history = History::load(home.path()).unwrap();
        assert_eq!(history.names(), ["older", "newer"]);
        assert_eq!(
            History::load(home.path()).unwrap().names(),
            ["older", "newer"]
        );
    }

    #[test]
    fn older_records_refresh_cookbook_fields_without_changing_order_or_local_history() {
        let home = tempfile::tempdir().unwrap();
        let recipe = Recipe::load(home.path(), &crate::ModelName::lfm3()).unwrap();
        let directory = home
            .path()
            .join("models")
            .join(&recipe.model.source.id)
            .join(&recipe.model.source.revision);
        security::private_dir(&directory).unwrap();
        snapshot(&directory);
        // This is the catalog shape before cookbook metadata was introduced.
        security::write(
            &home.path().join("models.json"),
            &serde_json::json!([
                {"name":"other","created":1,"updated":2,"last_used":12},
                {"name":"lfm3","created":3,"updated":4,"last_used":11,
                 "source":recipe.model.source.id,"revision":recipe.model.source.revision,
                 "size_bytes":123,"context_length":8192,"engine":"vllm-metal"}
            ])
            .to_string(),
        )
        .unwrap();
        let history = History::load(home.path()).unwrap();
        history.refresh(home.path()).unwrap();
        let original = serde_json::to_value(history.details(None)).unwrap();
        assert_eq!(history.names(), ["other", "lfm3"]);
        assert_eq!(original[1]["created"], 3);
        assert_eq!(original[1]["last_used"], 11);
        assert_eq!(original[1]["display_name"], "LFM3-1.7B");
        assert_eq!(original[1]["parameter_size"], "1.7B");
        assert_eq!(original[1]["recipe_quantization"], "4bit");
        assert_eq!(original[1]["limits"]["model_context"], 262144);
        assert_eq!(original[0]["display_name"], serde_json::Value::Null);
        assert_eq!(
            original[0]["capabilities"]["tools"],
            serde_json::Value::Null
        );
        let updated = history.records.lock().unwrap()[1].updated;
        // Deterministic timestamp so this checks metadata changes without sleeps.
        history.records.lock().unwrap()[1].updated = 10;
        history.save(&history.records.lock().unwrap()).unwrap();
        security::private_dir(&home.path().join("cookbooks/models/lfm3")).unwrap();
        let mut cookbook: toml::Value =
            toml::from_str(include_str!("../cookbooks/models/lfm3/lfm3.toml")).unwrap();
        let metadata = cookbook["model"]["metadata"].as_table_mut().unwrap();
        metadata.insert("display-name".into(), "My LFM3".into());
        metadata.insert("knowledge-cutoff".into(), "2026-01-01".into());
        cookbook["model"]["metadata"]["capabilities"]
            .as_table_mut()
            .unwrap()
            .insert("structured-output".into(), true.into());
        cookbook["model"]["metadata"]["limits"]
            .as_table_mut()
            .unwrap()
            .insert("input".into(), 16384.into());
        cookbook["model"]["metadata"]["limits"]
            .as_table_mut()
            .unwrap()
            .insert("output".into(), 2048.into());
        security::write(
            &home.path().join("cookbooks/models/lfm3/lfm3.toml"),
            &toml::to_string(&cookbook).unwrap(),
        )
        .unwrap();
        let refreshed = History::load(home.path()).unwrap();
        refreshed.refresh(home.path()).unwrap();
        let details = serde_json::to_value(refreshed.details(None)).unwrap();
        assert_eq!(refreshed.names(), ["other", "lfm3"]);
        assert_eq!(details[1]["display_name"], "My LFM3");
        assert_eq!(details[1]["knowledge_cutoff"], "2026-01-01");
        assert_eq!(details[1]["capabilities"]["structured_output"], true);
        assert_eq!(details[1]["limits"]["input"], 8192);
        assert_eq!(details[1]["limits"]["output"], 2048);
        assert_eq!(details[1]["created"], 3);
        assert_eq!(details[1]["last_used"], 11);
        assert!(details[1]["updated"].as_u64().unwrap() >= updated);
        assert_eq!(
            serde_json::to_value(History::load(home.path()).unwrap().details(None)).unwrap(),
            details
        );
        assert!(!home.path().join("runtimes").exists());
    }

    #[test]
    fn omitted_recipe_metadata_stays_unknown_instead_of_becoming_false() {
        let home = tempfile::tempdir().unwrap();
        let mut recipe = snapshot(home.path());
        recipe.model.metadata = Default::default();
        let history = History::load(home.path()).unwrap();
        recipe.name = "custom".parse().unwrap();
        history.pulled(&recipe, home.path()).unwrap();
        let reloaded = History::load(home.path()).unwrap();
        let details = serde_json::to_value(reloaded.details(None)).unwrap();
        for field in [
            "display_name",
            "parameter_size",
            "recipe_quantization",
            "family",
            "lab",
            "license",
            "release_date",
            "knowledge_cutoff",
            "supported_apis",
        ] {
            assert_eq!(details[0][field], serde_json::Value::Null, "{field}");
        }
        assert_eq!(
            details[0]["modalities"],
            serde_json::json!({"input":null,"output":null})
        );
        assert_eq!(
            details[0]["capabilities"],
            serde_json::json!({"tools":null,"structured_output":null,"reasoning":null,"temperature":null,"top_p":null,"top_k":null})
        );
        assert_eq!(
            details[0]["limits"],
            serde_json::json!({"context":8192,"model_context":null,"input":null,"output":null})
        );
    }

    #[test]
    fn draft_lifetime_follows_the_last_recipe_and_removal_rolls_back_both_parts() {
        let home = tempfile::tempdir().unwrap();
        let root = home.path();
        let history = History::load(root).unwrap();
        let mut recipe = Recipe::load(root, &"qwen4".parse().unwrap()).unwrap();
        let first = recipe.name.clone();
        let seed = |source: &Source, size| {
            let path = source.path(root);
            security::private_dir(&path).unwrap();
            let manifest = serde_json::json!({"model":source.id,"revision":source.revision,"files":[{"name":"model.safetensors","size":size}]});
            security::write(&path.join("complete.json"), &manifest.to_string()).unwrap();
            security::write(&path.join("config.json"), "{}").unwrap();
            path
        };
        let target = seed(&recipe.model.source, 100);
        let draft = seed(recipe.draft.as_ref().unwrap(), 5);
        history.pulled(&recipe, &target).unwrap();
        let record = &history.details([(
            "qwen4",
            ModelState::Ready {
                since: 42,
                busy: true,
                version: &recipe.version,
            },
        )])[0];
        assert_eq!(record.model.size_bytes, Some(105));
        assert_eq!(record.model.recipe_quantization.as_deref(), Some("4bit"));
        assert!(record.model.quantization.is_none());
        assert_eq!(record.model.engine.as_deref(), Some("splash"));
        assert_eq!(record.model.draft, recipe.draft);
        assert!(record.loaded);

        recipe.name = "other".parse().unwrap();
        recipe.model.source.revision = "a".repeat(40);
        let other = seed(&recipe.model.source, 200);
        history.pulled(&recipe, &other).unwrap();
        let history = History::load(root).unwrap();
        history.remove(&first, None, []).unwrap();
        assert!(!target.exists() && draft.exists() && other.exists());

        // A failure staging the second snapshot restores the first.
        let unexpected = draft.join("unexpected.txt");
        fs::write(&unexpected, "keep").unwrap();
        assert!(history.remove(&recipe.name, None, []).is_err());
        assert!(other.exists() && draft.exists());
        assert_eq!(history.names(), ["other"]);
        fs::remove_file(unexpected).unwrap();
        history.remove(&recipe.name, None, []).unwrap();
        assert!(!other.exists() && !draft.exists());
    }
}
