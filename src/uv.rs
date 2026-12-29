//! Prepare a validated Python project using uv. Model files stay outside the runtime.
use std::path::Path;

use anyhow::{Context, Result, ensure};
use sha2::{Digest, Sha256};
use tokio::time::Instant;
use tokio_util::sync::CancellationToken;

use crate::{
    runtime::{Environment, install_command},
    security,
};

#[derive(Debug, PartialEq, Eq)]
pub(crate) struct Project {
    directory: String,
    manifest: String,
    config: String,
}

impl Project {
    /// Read the concrete version from the approved project for both the
    /// environment identity and the installed package check.
    pub fn reviewed(
        engine: &str,
        bundled: &str,
        parent: Option<String>,
        request: &toml::Table,
    ) -> Result<(Self, crate::requirements::Target, String)> {
        let mut project: toml::Value = toml::from_str(bundled)?;
        if let Some(local) = parent {
            ensure!(
                toml::from_str::<toml::Value>(&local)? == project,
                "{engine} engine sources and security settings are protected"
            );
        }
        let version = project["tool"]["cook"]["version"]
            .as_str()
            .unwrap()
            .to_owned();
        crate::runtime::check_version(engine, request, &version)?;
        let target = crate::requirements::Target::read(&project)?;
        project["tool"].as_table_mut().unwrap().remove("cook");
        Ok((Self::new(engine, &version, &project)?, target, version))
    }

    pub fn new(engine: &str, version: &str, project: &toml::Value) -> Result<Self> {
        let mut config = toml::Table::new();
        let indexes = project
            .get("tool")
            .and_then(|tool| tool.get("uv"))
            .and_then(|uv| uv.get("index"))
            .context("Missing package indexes in uv project")?;
        config.insert("index".into(), indexes.clone());
        config.insert("index-strategy".into(), "first-index".into());
        let manifest = toml::to_string_pretty(project)?;
        let inputs = format!(
            "{engine}-{version}\n{}\n{}\n{manifest}",
            std::env::consts::OS,
            std::env::consts::ARCH,
        );
        let digest = format!("{:x}", Sha256::digest(inputs.as_bytes()));
        Ok(Self {
            directory: format!("{engine}-{}", &digest[..16]),
            manifest,
            config: toml::to_string_pretty(&config)?,
        })
    }

    pub fn cache_key(&self) -> &str {
        &self.directory
    }

    pub async fn prepare(
        &self,
        home: &Path,
        log: &Path,
        cancel: &CancellationToken,
        deadline: Instant,
    ) -> Result<Environment> {
        let runtimes = home.join("runtimes");
        security::private_dir(&runtimes)?;
        let runtime = runtimes.join(self.cache_key());
        security::private_dir(&runtime)?;
        let manifest = runtime.join("pyproject.toml");
        let contents = self.manifest.as_str();
        if security::read(&manifest)?.as_deref() != Some(contents) {
            security::write(&manifest, contents)?;
        }
        let uv_config = runtime.join("uv.toml");
        security::write(&uv_config, &self.config)?;
        // uv creates Python, .venv, and uv.lock locally from the cookbook entry.
        // Later starts reuse the lock and audit/repair the installed environment.
        let mut command = security::command("uv");
        if runtime.join("uv.lock").exists() {
            command.arg("sync").arg("--locked");
        } else {
            command.arg("sync");
        }
        command
            .args(["--managed-python", "--no-dev"])
            .arg("--config-file")
            .arg(&uv_config)
            .arg("--project")
            .arg(&runtime)
            // Keep inherited uv settings from redirecting this runtime elsewhere.
            .env("UV_PROJECT_ENVIRONMENT", runtime.join(".venv"))
            .env_remove("HF_TOKEN")
            .env_remove("HUGGING_FACE_HUB_TOKEN")
            .env_remove("VIRTUAL_ENV")
            .current_dir(&runtime);
        install_command(
            command,
            "Cannot launch process (is uv installed and on PATH?)",
            log,
            cancel,
            deadline,
        )
        .await?;

        let python = runtime.join(".venv/bin/python");
        ensure!(
            python.exists(),
            "uv did not create the runtime's Python executable"
        );
        Ok(Environment {
            directory: runtime,
            executable: python,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cache_identity_includes_engine_revision_and_project() {
        let mut project: toml::Value = toml::from_str(
            r#"[[tool.uv.index]]
            name = "pypi"
            url = "https://pypi.org/simple"
            "#,
        )
        .unwrap();
        let directory = |engine, version, project: &toml::Value| {
            Project::new(engine, version, project).unwrap().directory
        };
        let original = directory("first", "v1", &project);
        assert_eq!(original, directory("first", "v1", &project));
        assert_ne!(original, directory("second", "v1", &project));
        assert_ne!(original, directory("first", "v2", &project));
        project["tool"]["uv"]["index"][0]["name"] = "different".into();
        assert_ne!(original, directory("first", "v1", &project));
    }
}
