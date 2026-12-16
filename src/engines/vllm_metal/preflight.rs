use std::{fs, path::Path};

use anyhow::{Context, Result, ensure};

use super::Runtime;
use crate::preflight::read_text;

pub(super) fn runtime(settings: &Runtime, runtime: &Path) -> Result<()> {
    let site = runtime.join(format!(".venv/lib/python{}/site-packages", settings.python));
    let mut vllm = 0;
    let mut metal = 0;
    let mut platform = 0;
    let mut metadata = 0;
    for entry in fs::read_dir(&site).context("Cannot inspect Python runtime metadata")? {
        let path = entry?.path();
        if !path
            .file_name()
            .is_some_and(|name| name.to_string_lossy().ends_with(".dist-info"))
        {
            continue;
        }
        let manifest = read_text(&path.join("METADATA"))?;
        let name = field(&manifest, "Name")
            .context("Package has no Name")?
            .to_ascii_lowercase()
            .replace('_', "-");
        let version = field(&manifest, "Version").context("Package has no Version")?;
        match name.as_str() {
            "vllm" => {
                ensure!(
                    version == format!("{}+cpu", settings.vllm.version),
                    "Unexpected vLLM engine installation"
                );
                vllm += 1;
            }
            "vllm-metal" => {
                ensure!(
                    version == settings.metal.version,
                    "Unexpected vLLM Metal installation"
                );
                metal += 1;
            }
            _ => {}
        }
        let entries = match read_text(&path.join("entry_points.txt")) {
            Ok(text) => text,
            Err(error)
                if error
                    .downcast_ref::<std::io::Error>()
                    .is_some_and(|error| error.kind() == std::io::ErrorKind::NotFound) =>
            {
                continue;
            }
            Err(error) => return Err(error),
        };
        let mut group = "";
        for line in entries.lines().map(str::trim) {
            if line.starts_with('[') && line.ends_with(']') {
                group = &line[1..line.len() - 1];
            } else if let Some((key, value)) = line.split_once('=') {
                let expected = match (group, key.trim()) {
                    ("vllm.platform_plugins", "metal") => {
                        Some((&mut platform, "vllm_metal:register"))
                    }
                    ("vllm.general_plugins", "metal_model_metadata") => {
                        Some((&mut metadata, "vllm_metal.compat:register_model_compat"))
                    }
                    _ => None,
                };
                if let Some((count, expected)) = expected {
                    ensure!(
                        name == "vllm-metal" && value.trim() == expected,
                        "Unexpected vLLM plugin registration"
                    );
                    *count += 1;
                }
            }
        }
    }
    ensure!(
        vllm == 1 && metal == 1,
        "Required vLLM packages are missing or duplicated"
    );
    ensure!(
        platform == 1 && metadata == 1,
        "Required vLLM plugins are missing or duplicated"
    );
    Ok(())
}

fn field<'a>(metadata: &'a str, name: &str) -> Option<&'a str> {
    metadata
        .lines()
        .take_while(|line| !line.is_empty())
        .filter_map(|line| line.split_once(':'))
        .find_map(|(key, value)| (key == name).then_some(value.trim()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::recipe::Recipe;

    #[test]
    fn installed_packages_and_plugin_registrations_are_checked() {
        let home = tempfile::tempdir().unwrap();
        let recipe = Recipe::load(home.path(), &crate::ModelName::lfm3()).unwrap();
        let site = home.path().join(".venv/lib/python3.12/site-packages");
        for (name, version) in [("vllm", "0.34.0+cpu"), ("vllm-metal", "0.34.0")] {
            let dist = site.join(format!("{name}.dist-info"));
            fs::create_dir_all(&dist).unwrap();
            fs::write(
                dist.join("METADATA"),
                format!("Name: {name}\nVersion: {version}\n"),
            )
            .unwrap();
        }
        let entries = site.join("vllm-metal.dist-info/entry_points.txt");
        fs::write(&entries, "[vllm.platform_plugins]\nmetal = vllm_metal:register\n[vllm.general_plugins]\nmetal_model_metadata = vllm_metal.compat:register_model_compat\n").unwrap();
        recipe.engine.check_runtime(home.path()).unwrap();
        fs::write(
            site.join("vllm.dist-info/METADATA"),
            "Name: vllm\nVersion: 0.1.0\n",
        )
        .unwrap();
        assert!(recipe.engine.check_runtime(home.path()).is_err());
        fs::write(
            site.join("vllm.dist-info/METADATA"),
            "Name: vllm\nVersion: 0.34.0+cpu\n",
        )
        .unwrap();
        fs::write(
            &entries,
            "[vllm.platform_plugins]\nmetal = untrusted:register\n",
        )
        .unwrap();
        assert!(recipe.engine.check_runtime(home.path()).is_err());
        fs::remove_file(&entries).unwrap();
        assert!(recipe.engine.check_runtime(home.path()).is_err());
    }
}
