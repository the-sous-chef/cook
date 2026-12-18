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
    let directory = open_dir(path)?.with_context(|| format!("{} disappeared", path.display()))?;
    // Older Cook versions created owned cache directories with mode 0755.
    // Tightening read/traverse access is safe; previously shared writes are not.
    if directory.metadata()?.mode() & 0o7777 != 0o700 {
        directory.set_permissions(fs::Permissions::from_mode(0o700))?;
    }
    Ok(())
}

pub(crate) fn open_dir(path: &Path) -> Result<Option<File>> {
    // Check the handle itself so a path replacement cannot redirect chmod.
    let directory = match OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_DIRECTORY | libc::O_NOFOLLOW | libc::O_CLOEXEC)
        .open(path)
    {
        Ok(directory) => directory,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(error) => {
            return Err(error)
                .with_context(|| format!("{} must be a directory, not a symlink", path.display()));
        }
    };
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
    Ok(Some(directory))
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

pub(crate) fn open_readonly(path: &Path) -> Result<Option<File>> {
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
    Ok(Some(file))
}

pub(crate) fn read(path: &Path) -> Result<Option<String>> {
    let Some(file) = open_readonly(path)? else {
        return Ok(None);
    };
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

pub(crate) fn random_key() -> Result<String> {
    let mut bytes = [0u8; 32];
    getrandom::fill(&mut bytes).context("Cannot generate random bytes")?;
    Ok(bytes.iter().map(|byte| format!("{byte:02x}")).collect())
}

pub(crate) fn command(program: impl AsRef<OsStr>) -> Command {
    let mut command = Command::new(program);
    // Exclude inherited package indexes, engine settings and loader overrides.
    command.env_clear();
    for name in [
        "HOME", "PATH", "USER", "LOGNAME", "TMPDIR", "LANG", "LC_ALL",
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
