//! Read local logs and record structured diagnostics. Persist only selected
//! fields because error chains can contain signed URLs, headers or user input.
mod rolling;

pub(crate) use rolling::{Cursor, append};

use std::{
    io::{self, Write},
    path::{Path, PathBuf},
    sync::OnceLock,
    time::Duration,
};

use anyhow::{Context, Result};
use serde::Serialize;
use time::{OffsetDateTime, format_description::well_known::Rfc3339};

use crate::{ModelName, security};

pub(crate) fn output_path(home: &Path, model: Option<&ModelName>) -> PathBuf {
    let stem = model.map_or("controller", ModelName::as_str);
    home.join(format!("{stem}.log"))
}

static SERVER_LOG: OnceLock<PathBuf> = OnceLock::new();

pub(crate) fn background(home: &Path) {
    let _ = SERVER_LOG.set(output_path(home, None));
}

pub(crate) fn server(message: std::fmt::Arguments<'_>) {
    if let Some(path) = SERVER_LOG.get() {
        let _ = append(path, format!("{message}\n").as_bytes());
    } else {
        eprintln!("{message}");
    }
}

fn error_path(home: &Path, model: Option<&ModelName>) -> PathBuf {
    let stem = model.map_or("controller", ModelName::as_str);
    home.join("logs").join(format!("{stem}.jsonl"))
}

pub(crate) async fn show(
    home: &Path,
    model: Option<&ModelName>,
    follow: bool,
    json: bool,
) -> Result<()> {
    let path = if json {
        error_path(home, model)
    } else {
        output_path(home, model)
    };

    let mut cursor = Cursor::default();
    loop {
        let result = if json && security::open_dir(home)?.is_none() {
            Ok(false)
        } else {
            let mut output = io::stdout().lock();
            cursor.copy(&path, &mut output, u64::MAX).and_then(|found| {
                output.flush()?;
                Ok(found)
            })
        };
        match result {
            Ok(false) if !follow => {
                let name = model.map_or("the Cook server", ModelName::as_str);
                if json {
                    eprintln!("No recorded errors for {name}");
                } else {
                    eprintln!("No logs yet for {name}");
                }
            }
            Ok(_) => {}
            Err(error)
                if error
                    .downcast_ref::<io::Error>()
                    .is_some_and(|e| e.kind() == io::ErrorKind::BrokenPipe) =>
            {
                return Ok(());
            }
            Err(error) => return Err(error),
        }
        if !follow {
            return Ok(());
        }
        tokio::time::sleep(Duration::from_millis(250)).await;
    }
}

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
        security::private_dir(&home.join("logs"))?;
        let path = error_path(home, self.model);
        let mut entry = serde_json::to_value(self)?;
        entry["timestamp"] = OffsetDateTime::now_utc().format(&Rfc3339)?.into();
        let mut line = serde_json::to_vec(&entry)?;
        line.push(b'\n');
        append(&path, &line)?;
        Ok(path)
    }
}

pub(crate) fn remove(home: &Path, name: &ModelName) -> Result<()> {
    for path in [output_path(home, Some(name)), error_path(home, Some(name))] {
        rolling::remove(&path)
            .with_context(|| format!("removed {name} but could not delete its logs"))?;
    }
    Ok(())
}
