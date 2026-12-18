//! One active log and three generations. Coordinate separate CLI and controller
//! processes on the containing directory, which survives every rename.
use std::{
    fs::{self, File},
    io::{self, Read, Seek, SeekFrom, Write},
    os::unix::fs::MetadataExt,
    path::{Path, PathBuf},
};

use anyhow::{Context, Result};
use fs2::FileExt;

use crate::security;

const MAX_BYTES: u64 = 10_000_000;
const BACKUPS: usize = 3;

fn generation(path: &Path, index: usize) -> PathBuf {
    if index == 0 {
        path.to_owned()
    } else {
        path.with_added_extension(index.to_string())
    }
}

fn directory(path: &Path) -> Result<Option<File>> {
    security::open_dir(path.parent().context("Missing log directory")?)
}

pub(crate) fn append(path: &Path, bytes: &[u8]) -> Result<()> {
    let dir = directory(path)?.context("Missing log directory")?;
    FileExt::lock_exclusive(&dir)?;
    let mut file = security::private_file(path, true)?;
    let size = file.metadata()?.len();
    // Each write is one complete Cook record or a bounded chunk of child output.
    if size > 0 && size.saturating_add(bytes.len() as u64) > MAX_BYTES {
        for index in (0..BACKUPS).rev() {
            let from = generation(path, index);
            if index == 0 || security::open_readonly(&from)?.is_some() {
                fs::rename(&from, generation(path, index + 1))
                    .with_context(|| format!("Cannot rotate {}", from.display()))?;
            }
        }
        file = security::private_file(path, true)?;
    }
    file.write_all(bytes)?;
    Ok(())
}

pub(super) fn remove(path: &Path) -> Result<()> {
    let Some(dir) = directory(path)? else {
        return Ok(());
    };
    FileExt::lock_exclusive(&dir)?;
    for index in 0..=BACKUPS {
        let file = generation(path, index);
        match fs::remove_file(&file) {
            Ok(()) => {}
            Err(e) if e.kind() == io::ErrorKind::NotFound => {}
            Err(e) => return Err(e).with_context(|| format!("Cannot delete {}", file.display())),
        }
    }
    Ok(())
}

#[derive(Clone, Copy, Default)]
pub(crate) struct Cursor {
    id: Option<(u64, u64)>,
    offset: u64,
}

struct Segment {
    file: File,
    id: (u64, u64),
    start: u64,
    end: u64,
}

impl Cursor {
    pub fn end(path: &Path) -> Result<Self> {
        let dir = directory(path)?.context("Missing log directory")?;
        FileExt::lock_shared(&dir)?;
        let meta = security::private_file(path, true)?.metadata()?;
        Ok(Self {
            id: Some((meta.dev(), meta.ino())),
            offset: meta.len(),
        })
    }

    // Snapshot handles and lengths under a shared lock, then release it before
    // doing any potentially slow reads or writing to a terminal or pipe.
    fn pending(&self, path: &Path) -> Result<Vec<Segment>> {
        let mut segments = Vec::new();
        let Some(dir) = directory(path)? else {
            return Ok(segments);
        };
        FileExt::lock_shared(&dir)?;
        for index in 0..=BACKUPS {
            let Some(file) = security::open_readonly(&generation(path, index))? else {
                continue;
            };
            let meta = file.metadata()?;
            let id = (meta.dev(), meta.ino());
            let same = Some(id) == self.id;
            let start = if same && meta.len() >= self.offset {
                self.offset
            } else {
                0
            };
            segments.push(Segment {
                file,
                id,
                start,
                end: meta.len(),
            });
            if same {
                break;
            }
        }
        Ok(segments)
    }

    /// Copy in time order, including unread bytes from files rotated between polls.
    pub fn copy(&mut self, path: &Path, output: &mut impl Write, mut limit: u64) -> Result<bool> {
        let segments = self.pending(path)?;
        if segments.is_empty() {
            *self = Self::default();
            return Ok(false);
        }
        for mut part in segments.into_iter().rev() {
            part.file.seek(SeekFrom::Start(part.start))?;
            let count = io::copy(
                &mut part.file.take(limit.min(part.end - part.start)),
                output,
            )?;
            self.id = Some(part.id);
            self.offset = part.start + count;
            limit -= count;
            if limit == 0 {
                break;
            }
        }
        Ok(true)
    }

    /// Read only the last bytes since this launch, even if it crossed a rollover.
    pub fn tail(&self, path: &Path, limit: usize) -> Result<Vec<u8>> {
        let mut bytes = vec![0; limit];
        let mut start = limit;
        for mut part in self.pending(path)? {
            let n = (part.end - part.start).min(start as u64) as usize;
            part.file.seek(SeekFrom::Start(part.end - n as u64))?;
            part.file.read_exact(&mut bytes[start - n..start])?;
            start -= n;
            if start == 0 {
                break;
            }
        }
        bytes.drain(..start);
        Ok(bytes)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn keeps_three_backups_and_reads_only_new_bytes_across_the_boundary() {
        let home = tempfile::tempdir().unwrap();
        let path = home.path().join("controller.log");
        for (index, bytes) in [(1, "second"), (2, "first"), (3, "expired")] {
            append(&generation(&path, index), bytes.as_bytes()).unwrap();
        }
        security::private_file(&path, true)
            .unwrap()
            .set_len(MAX_BYTES - 4)
            .unwrap();
        let mut cursor = Cursor::end(&path).unwrap();
        append(&path, b"head").unwrap();
        assert_eq!(fs::metadata(&path).unwrap().len(), MAX_BYTES);
        append(&path, b"tail").unwrap();

        assert_eq!(fs::read_dir(home.path()).unwrap().count(), 4);
        assert_eq!(fs::read(&path).unwrap(), b"tail");
        assert_eq!(fs::metadata(generation(&path, 1)).unwrap().len(), MAX_BYTES);
        assert_eq!(fs::read(generation(&path, 2)).unwrap(), b"second");
        assert_eq!(fs::read(generation(&path, 3)).unwrap(), b"first");
        for index in 0..=BACKUPS {
            assert_eq!(
                fs::metadata(generation(&path, index)).unwrap().mode() & 0o777,
                0o600
            );
        }

        assert_eq!(cursor.tail(&path, 64).unwrap(), b"headtail");
        assert_eq!(cursor.tail(&path, 6).unwrap(), b"adtail");
        let mut seen = Vec::new();
        cursor.copy(&path, &mut seen, 5).unwrap();
        assert_eq!(seen, b"headt");
        cursor.copy(&path, &mut seen, 5).unwrap();
        cursor.copy(&path, &mut seen, 5).unwrap();
        assert_eq!(seen, b"headtail");
    }

    #[test]
    fn concurrent_writers_rotate_once_and_preserve_each_record() {
        let home = tempfile::tempdir().unwrap();
        let path = home.path().join("controller.jsonl");
        security::private_file(&path, true)
            .unwrap()
            .set_len(MAX_BYTES)
            .unwrap();
        std::thread::scope(|scope| {
            for i in 0..8 {
                let path = &path;
                scope.spawn(move || append(path, format!("[{i}]\n").as_bytes()).unwrap());
            }
        });
        let contents = fs::read_to_string(&path).unwrap();
        let mut lines: Vec<_> = contents.lines().collect();
        lines.sort_unstable();
        assert_eq!(
            lines,
            ["[0]", "[1]", "[2]", "[3]", "[4]", "[5]", "[6]", "[7]"]
        );
        assert_eq!(fs::metadata(generation(&path, 1)).unwrap().len(), MAX_BYTES);
        assert!(!generation(&path, 2).exists());
    }
}
