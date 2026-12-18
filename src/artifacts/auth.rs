//! Read the active Hugging Face login without touching the Hub's model cache.
use std::{env, ffi::OsString, fmt, path::PathBuf};

use anyhow::{Context, Result};
use reqwest::{Response, StatusCode};

use crate::security;

pub(crate) fn token() -> Option<String> {
    resolve(|name| env::var_os(name))
}

fn resolve(get: impl Fn(&str) -> Option<OsString>) -> Option<String> {
    for name in ["HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"] {
        if let Some(value) = get(name).filter(|v| !v.is_empty()) {
            return clean(value.to_str()?);
        }
    }
    if let Some(value) = get("HF_HUB_DISABLE_IMPLICIT_TOKEN")
        && matches!(
            value.to_string_lossy().to_ascii_uppercase().as_str(),
            "1" | "ON" | "TRUE" | "YES"
        )
    {
        return None;
    }
    let path = |key| get(key).filter(|v| !v.is_empty()).map(PathBuf::from);
    let file = path("HF_TOKEN_PATH")
        .or_else(|| path("HF_HOME").map(|p| p.join("token")))
        .or_else(|| path("XDG_CACHE_HOME").map(|p| p.join("huggingface/token")))
        .or_else(|| path("HOME").map(|p| p.join(".cache/huggingface/token")))?;
    // Only the active login. Never choose another account from stored_tokens.
    // A missing or unreadable implicit login must not block public downloads.
    let value = security::read(&file).ok()??;
    clean(&value)
}

fn clean(value: &str) -> Option<String> {
    let value = value.trim();
    (!value.is_empty() && value.bytes().all(|b| b.is_ascii_graphic())).then(|| value.to_owned())
}

// Keep the HTTP status for structured logs while giving the caller a safe,
// actionable message. Never echo response text or signed download URLs.
#[derive(Debug)]
pub(super) struct Denied(String);

impl fmt::Display for Denied {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

pub(super) fn check_access(response: &Response, repo: &str, signed_in: bool) -> Result<()> {
    let code = response
        .headers()
        .get("x-error-code")
        .and_then(|v| v.to_str().ok());
    let url = format!("https://huggingface.co/{repo}");
    let problem = match (response.status(), code) {
        (StatusCode::UNAUTHORIZED | StatusCode::FORBIDDEN, Some("GatedRepo")) => {
            format!("This model is gated. Request access or accept the terms at {url}.")
        }
        (StatusCode::FORBIDDEN, _) => {
            format!(
                "Hugging Face denied access. Check permissions and any access requirements at {url}."
            )
        }
        (StatusCode::UNAUTHORIZED, _) | (StatusCode::NOT_FOUND, Some("RepoNotFound")) => {
            format!("Cannot access {url}. Check the repository name and account permissions.")
        }
        _ => return Ok(()),
    };
    let hint = if signed_in {
        "Check that the token has read access. Update 'HF_TOKEN' or run 'hf auth login' again."
    } else {
        "Run 'hf auth login' or set 'HF_TOKEN' to a token with read access."
    };
    response
        .error_for_status_ref()
        .map_err(reqwest::Error::without_url)
        .with_context(|| Denied(format!("{problem} {hint}")))?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{collections::HashMap, fs, os::unix::fs::symlink};

    #[test]
    fn reads_only_the_active_login_in_hub_precedence_order() {
        let tmp = tempfile::tempdir().unwrap();
        let mut vars = HashMap::<&str, OsString>::new();
        for (key, base, suffix, value) in [
            ("HOME", "home", ".cache/huggingface/token", "default"),
            ("XDG_CACHE_HOME", "xdg", "huggingface/token", "xdg"),
            ("HF_HOME", "custom", "token", "custom"),
            ("HF_TOKEN_PATH", "active", "", "active"),
        ] {
            let path = tmp.path().join(base);
            vars.insert(key, path.clone().into());
            let file = if suffix.is_empty() {
                path
            } else {
                path.join(suffix)
            };
            fs::create_dir_all(file.parent().unwrap()).unwrap();
            fs::write(file, format!("{value}\n")).unwrap();
            assert_eq!(resolve(|k| vars.get(k).cloned()).as_deref(), Some(value));
        }
        vars.insert("HF_HUB_DISABLE_IMPLICIT_TOKEN", "yes".into());
        assert!(resolve(|k| vars.get(k).cloned()).is_none());
        vars.insert("HUGGING_FACE_HUB_TOKEN", "alternate".into());
        assert_eq!(
            resolve(|k| vars.get(k).cloned()).as_deref(),
            Some("alternate")
        );
        vars.insert("HF_TOKEN", "explicit".into());
        assert_eq!(
            resolve(|k| vars.get(k).cloned()).as_deref(),
            Some("explicit")
        );
    }

    #[test]
    fn absent_unsafe_or_invalid_login_leaves_requests_anonymous() {
        let tmp = tempfile::tempdir().unwrap();
        let file = tmp.path().join("token");
        let lookup = || resolve(|name| (name == "HF_TOKEN_PATH").then(|| file.clone().into()));
        assert!(lookup().is_none());
        for text in ["  ", "token\nsecond line"] {
            fs::write(&file, text).unwrap();
            assert!(lookup().is_none());
        }
        fs::remove_file(&file).unwrap();
        fs::write(tmp.path().join("other"), "another-file").unwrap();
        symlink("other", &file).unwrap();
        assert!(lookup().is_none());
    }
}
