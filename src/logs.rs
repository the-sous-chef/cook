//! Cook's structured diagnostics. Only explicitly selected fields are persisted.
//! Error chains can contain signed URLs, headers, or fragments of user input.
use std::{
    fs,
    io::{self, Write},
    path::{Path, PathBuf},
};

use anyhow::{Context, Result};
use serde::Serialize;
use time::{OffsetDateTime, format_description::well_known::Rfc3339};

use crate::{ModelName, security};

#[derive(Serialize)]
pub(crate) struct Event<'a> {
    level: &'static str,
    command: &'static str,
    code: &'static str,
    #[serde(skip_serializing_if = "Option::is_none")]
    model: Option<&'a ModelName>,
    #[serde(skip_serializing_if = "Option::is_none")]
    engine: Option<&'static str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub exit_code: Option<i32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub http_status: Option<u16>,
    #[serde(skip_serializing_if = "Option::is_none")]
    os_error: Option<i32>,
}

impl<'a> Event<'a> {
    pub fn error(command: &'static str, code: &'static str) -> Self {
        Self {
            level: "error",
            command,
            code,
            model: None,
            engine: None,
            exit_code: None,
            http_status: None,
            os_error: None,
        }
    }

    pub fn for_model(mut self, name: &'a ModelName, engine: &'static str) -> Self {
        self.model = Some(name);
        self.engine = Some(engine);
        self
    }

    pub fn cause(mut self, error: &anyhow::Error) -> Self {
        self.os_error = error
            .downcast_ref::<io::Error>()
            .and_then(io::Error::raw_os_error);
        self.http_status = error
            .downcast_ref::<reqwest::Error>()
            .and_then(reqwest::Error::status)
            .map(|s| s.as_u16());
        self
    }

    // Logging is best effort. A full disk must not hide the original failure.
    pub fn record(&self, home: &Path) -> Option<PathBuf> {
        self.append(home).ok()
    }

    fn append(&self, home: &Path) -> Result<PathBuf> {
        let dir = home.join("logs");
        security::private_dir(&dir)?;
        let stem = self.model.map_or("controller", ModelName::as_str);
        let path = dir.join(format!("{stem}.jsonl"));
        let mut entry = serde_json::to_value(self)?;
        entry["timestamp"] = OffsetDateTime::now_utc().format(&Rfc3339)?.into();
        let mut line = serde_json::to_vec(&entry)?;
        line.push(b'\n');
        let mut file = security::private_file(&path, true)?;
        file.write_all(&line)?;
        Ok(path)
    }
}

pub(crate) fn remove(home: &Path, name: &ModelName) -> Result<()> {
    delete(&home.join(format!("{name}.log")), name)?;
    let dir = home.join("logs");
    if dir.try_exists()? {
        security::private_dir(&dir)
            .with_context(|| format!("removed {name} but could not access {}", dir.display()))?;
        delete(&dir.join(format!("{name}.jsonl")), name)?;
    }
    Ok(())
}

fn delete(path: &Path, name: &ModelName) -> Result<()> {
    match fs::remove_file(path) {
        Ok(()) => Ok(()),
        Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(()),
        Err(e) => Err(e)
            .with_context(|| format!("removed {name} but could not delete {}", path.display())),
    }
}
