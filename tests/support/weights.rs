use std::{
    fs,
    path::{Path, PathBuf},
    process::Command,
};

use anyhow::{Result, ensure};

/// Optionally clone cached weights for repeated Apple Silicon tests. Cook
/// still downloads the metadata and creates manifests in the fresh home.
pub fn seed(home: &Path, model: &toml::Value) -> Result<PathBuf> {
    let path = Path::new("models")
        .join(model["id"].as_str().unwrap())
        .join(model["revision"].as_str().unwrap());
    let destination = home.join(&path);
    if let Some(seed) = std::env::var_os("COOK_TEST_HOME") {
        let source = Path::new(&seed).join(&path);
        if source.try_exists()? {
            fs::create_dir_all(&destination)?;
            for file in fs::read_dir(source)? {
                let file = file?;
                if file.file_type()?.is_file()
                    && file.path().extension().is_some_and(|s| s == "safetensors")
                {
                    ensure!(
                        Command::new("/bin/cp")
                            .arg("-c")
                            .arg(file.path())
                            .arg(&destination)
                            .status()?
                            .success(),
                        "Cannot clone model weights"
                    );
                }
            }
        }
    }
    Ok(destination)
}
