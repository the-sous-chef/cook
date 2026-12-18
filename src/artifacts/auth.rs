//! Read the active Hugging Face login without touching the Hub's model cache.
use std::{env, ffi::OsString, path::PathBuf};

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
