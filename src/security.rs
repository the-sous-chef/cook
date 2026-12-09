use std::{
    env,
    ffi::OsStr,
    fs::{self, File, OpenOptions},
    io::Write,
    os::unix::fs::{DirBuilderExt, MetadataExt, OpenOptionsExt, PermissionsExt},
    path::Path,
};

use anyhow::{Context, Result, ensure};
use tokio::process::Command;

pub(crate) fn private_dir(path: &Path) -> Result<()> {
    fs::DirBuilder::new()
        .recursive(true)
        .mode(0o700)
        .create(path)?;
    // Open the directory itself, refusing symlinks, and change permissions on
    // that descriptor so a path replacement cannot redirect chmod.
    let directory = OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_DIRECTORY | libc::O_NOFOLLOW | libc::O_CLOEXEC)
        .open(path)
        .with_context(|| format!("{} must be a directory, not a symlink", path.display()))?;
    let metadata = directory.metadata()?;
    ensure!(
        metadata.uid() == unsafe { libc::geteuid() },
        "{} must be owned by you",
        path.display()
    );
    ensure!(
        metadata.mode() & 0o022 == 0,
        "{} is writable by other users; refusing to reuse it",
        path.display()
    );
    // Older Cook versions created owned cache directories with mode 0755.
    // Tightening read/traverse access is safe; previously shared writes are not.
    if metadata.mode() & 0o7777 != 0o700 {
        directory.set_permissions(fs::Permissions::from_mode(0o700))?;
    }
    Ok(())
}

fn check_file(file: &File, path: &Path) -> Result<()> {
    let metadata = file.metadata()?;
    ensure!(
        metadata.is_file()
            && metadata.uid() == unsafe { libc::geteuid() }
            && metadata.mode() & 0o022 == 0,
        "{} must be a regular file owned by you and not writable by others",
        path.display()
    );
    Ok(())
}

pub(crate) fn read(path: &Path) -> Result<Option<String>> {
    let mut options = OpenOptions::new();
    options
        .read(true)
        .custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK);
    let file = match options.open(path) {
        Ok(file) => file,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(error) => {
            return Err(error).with_context(|| format!("Cannot safely open {}", path.display()));
        }
    };
    check_file(&file, path)?;
    ensure!(
        file.metadata()?.len() <= 64 * 1024,
        "{} is too large",
        path.display()
    );
    use std::io::Read;
    let mut contents = String::new();
    file.take(64 * 1024 + 1).read_to_string(&mut contents)?;
    ensure!(
        contents.len() <= 64 * 1024,
        "{} is too large",
        path.display()
    );
    Ok(Some(contents))
}

pub(crate) fn private_file(path: &Path, append: bool) -> Result<File> {
    let file = OpenOptions::new()
        .read(true)
        .write(true)
        .append(append)
        .create(true)
        .truncate(false)
        .mode(0o600)
        .custom_flags(libc::O_NOFOLLOW | libc::O_NONBLOCK)
        .open(path)?;
    check_file(&file, path)?;
    file.set_permissions(fs::Permissions::from_mode(0o600))?;
    Ok(file)
}

pub(crate) fn write(path: &Path, contents: &str) -> Result<()> {
    let mut file = private_file(path, false)?;
    file.set_len(0)?;
    file.write_all(contents.as_bytes())?;
    Ok(())
}

pub(crate) fn api_key(home: &Path) -> Result<String> {
    let path = home.join("api-key");
    if let Some(key) = read(&path)? {
        let key = key.trim();
        ensure!(
            fs::metadata(&path)?.mode() & 0o077 == 0,
            "API key must have permissions 0600"
        );
        ensure!(
            key.len() == 64 && key.bytes().all(|c| c.is_ascii_hexdigit()),
            "Invalid Cook API key"
        );
        return Ok(key.into());
    }
    let key = random_key()?;
    match OpenOptions::new()
        .write(true)
        .create_new(true)
        .mode(0o600)
        .open(&path)
    {
        Ok(mut file) => file.write_all(format!("{key}\n").as_bytes())?,
        Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => return api_key(home),
        Err(error) => return Err(error).context("Cannot save API key"),
    }
    Ok(key)
}

pub(crate) fn random_key() -> Result<String> {
    let mut bytes = [0u8; 32];
    getrandom::fill(&mut bytes).context("Cannot generate API key")?;
    Ok(bytes.iter().map(|byte| format!("{byte:02x}")).collect())
}

pub(crate) fn command(program: impl AsRef<OsStr>) -> Command {
    let mut command = Command::new(program);
    // Do not inherit UV_*, PYTHON*, VLLM_*, HF_ENDPOINT, or loader injections.
    command.env_clear();
    for name in [
        "HOME",
        "PATH",
        "USER",
        "LOGNAME",
        "TMPDIR",
        "LANG",
        "LC_ALL",
        "HF_HOME",
        "HF_HUB_CACHE",
        "HF_TOKEN",
        "HUGGING_FACE_HUB_TOKEN",
    ] {
        if let Some(value) = env::var_os(name) {
            command.env(name, value);
        }
    }
    command
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::os::unix::fs::symlink;

    #[test]
    fn legacy_owned_directories_become_private_without_following_symlinks() {
        let home = tempfile::tempdir().unwrap();
        let runtimes = home.path().join("runtimes");
        fs::create_dir(&runtimes).unwrap();
        fs::set_permissions(&runtimes, fs::Permissions::from_mode(0o755)).unwrap();
        private_dir(&runtimes).unwrap();
        assert_eq!(fs::metadata(&runtimes).unwrap().mode() & 0o777, 0o700);

        let target = home.path().join("target");
        fs::create_dir(&target).unwrap();
        fs::set_permissions(&target, fs::Permissions::from_mode(0o755)).unwrap();
        let link = home.path().join("link");
        symlink(&target, &link).unwrap();
        assert!(private_dir(&link).is_err());
        assert_eq!(fs::metadata(&target).unwrap().mode() & 0o777, 0o755);

        fs::set_permissions(&target, fs::Permissions::from_mode(0o777)).unwrap();
        assert!(private_dir(&target).is_err());
        assert_eq!(fs::metadata(&target).unwrap().mode() & 0o777, 0o777);
    }
}
