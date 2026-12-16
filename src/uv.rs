//! Prepare a validated Python project using uv. Model files stay outside the runtime.
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, ensure};
use sha2::{Digest, Sha256};
use tokio::{
    process::Command,
    time::{Instant, timeout_at},
};
use tokio_util::sync::CancellationToken;

use crate::{
    process::{Process, ProcessExit},
    security,
};

#[derive(Debug, PartialEq, Eq)]
pub(crate) struct Project {
    directory: String,
    manifest: String,
    config: String,
}

pub(crate) struct Environment {
    pub directory: PathBuf,
    pub python: PathBuf,
}

impl Project {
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

    pub async fn prepare(
        &self,
        home: &Path,
        log: &Path,
        cancel: &CancellationToken,
        deadline: Instant,
    ) -> Result<Environment> {
        let runtimes = home.join("runtimes");
        security::private_dir(&runtimes)?;
        let runtime = runtimes.join(&self.directory);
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
        install_command(command, log, cancel, deadline).await?;

        let python = runtime.join(".venv/bin/python");
        ensure!(
            python.exists(),
            "uv did not create the runtime's Python executable"
        );
        Ok(Environment {
            directory: runtime,
            python,
        })
    }
}

async fn install_command(
    command: Command,
    log: &Path,
    cancel: &CancellationToken,
    deadline: Instant,
) -> Result<()> {
    let output = security::private_file(log, true)?;
    let mut process = Process::spawn(command, &output)
        .context("Cannot launch process (is uv installed and on PATH?)")?;
    let result = tokio::select! {
        _ = cancel.cancelled() => Err(anyhow::anyhow!("Startup cancelled")),
        status = timeout_at(deadline, process.child.wait()) => match status {
            Ok(Ok(status)) if status.success() => Ok(()),
            Ok(Ok(status)) => Err(ProcessExit::Setup(status).into()),
            Ok(Err(error)) => Err(error.into()),
            Err(_) => Err(anyhow::anyhow!("Runtime preparation timed out")),
        }
    };
    process.shutdown().await;
    result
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
