//! Read the GGUF v3 metadata needed by Cook. Leave tensor loading to llama.cpp.
//! https://github.com/ggml-org/ggml/blob/master/docs/gguf.md
use std::{
    io::{BufRead, BufReader, Read},
    path::Path,
};

use anyhow::{Context, Result, bail, ensure};

use crate::{history::Quantization, security};

const MAX_METADATA: u64 = 128 * 1024 * 1024;
// A pretty-printed completion manifest must fit in Cook's 64 KiB read limit.
const MAX_SHARDS: usize = 128;

/// Repository-relative paths in llama.cpp load order. Store only the basenames
/// in the private snapshot so repository directories never become local paths.
pub(crate) fn files(first: &str) -> Result<Vec<String>> {
    ensure!(
        first.len() <= 200
            && first.ends_with(".gguf")
            && !first.contains("..")
            && first.split('/').all(|part| {
                crate::artifacts::safe_name(part) && part.as_bytes()[0].is_ascii_alphanumeric()
            }),
        "Expected a safe repository-relative .gguf path"
    );
    let single = || vec![first.to_owned()];
    let Some((prefix, total)) = first.strip_suffix(".gguf").unwrap().rsplit_once("-of-") else {
        return Ok(single());
    };
    let Some((stem, part)) = prefix.rsplit_once('-') else {
        return Ok(single());
    };
    let numeric = |s: &str| !s.is_empty() && s.bytes().all(|b| b.is_ascii_digit());
    if !numeric(part) || !numeric(total) {
        return Ok(single());
    }
    ensure!(
        part == "00001" && total.len() == 5,
        "Select the first GGUF shard, named <model>-00001-of-NNNNN.gguf"
    );
    let count = total.parse::<usize>()?;
    ensure!(
        (2..=MAX_SHARDS).contains(&count),
        "Expected 2 to {MAX_SHARDS} GGUF shards"
    );
    Ok((1..=count)
        .map(|i| format!("{stem}-{i:05}-of-{total}.gguf"))
        .collect())
}

pub(crate) fn basename(file: &str) -> &str {
    file.rsplit('/').next().unwrap()
}

#[derive(Default)]
pub(crate) struct Metadata {
    pub quantization: Option<Quantization>,
    pub parameter_size: Option<String>,
}

pub(crate) fn inspect(snapshot: &Path, paths: &[String]) -> Result<Metadata> {
    let mut inspection = Inspection::default();
    for (index, path) in paths.iter().enumerate() {
        inspection.check(&snapshot.join(basename(path)), index, paths.len())?;
    }
    Ok(inspection.metadata)
}

/// Check each shard as it arrives, before starting the next download.
#[derive(Default)]
pub(crate) struct Inspection {
    metadata: Metadata,
    tensors: u64,
    total: Option<u64>,
}

impl Inspection {
    pub fn check(&mut self, path: &Path, index: usize, parts: usize) -> Result<()> {
        let (metadata, tensors, total) = read_part(path, index, parts)
            .with_context(|| format!("Invalid GGUF checkpoint: {}", path.display()))?;
        if index == 0 {
            self.metadata = metadata;
            self.total = total;
        }
        ensure!(total == self.total, "Inconsistent GGUF tensor totals");
        self.tensors = self
            .tensors
            .checked_add(tensors)
            .context("GGUF tensor count overflow")?;
        if index + 1 == parts
            && let Some(total) = total
        {
            ensure!(
                total == self.tensors,
                "GGUF tensor count does not match the shard set"
            );
        }
        Ok(())
    }
}

fn read_part(path: &Path, index: usize, parts: usize) -> Result<(Metadata, u64, Option<u64>)> {
    let file = security::open_readonly(path)?.context("Missing GGUF model")?;
    let size = file.metadata()?.len();
    // Bound work even when a string or array length in the file is corrupt.
    let mut reader = BufReader::new(file).take(MAX_METADATA);
    let mut magic = [0; 8];
    reader
        .read_exact(&mut magic)
        .context("Truncated GGUF header")?;
    ensure!(
        &magic == b"GGUF\x03\0\0\0",
        "Expected a little-endian GGUF v3 model"
    );
    let tensors = read_u64(&mut reader)?;
    let fields = read_u64(&mut reader)?;
    ensure!(
        tensors > 0 && tensors <= size / 24 && (1..=65536).contains(&fields),
        "Invalid GGUF tensor or metadata count"
    );

    let mut architecture = false;
    let mut metadata = Metadata::default();
    let mut number = None;
    let mut count = None;
    let mut total = None;
    for _ in 0..fields {
        let key = short_string(&mut reader)?;
        let kind = read_u32(&mut reader)?;
        match key.as_slice() {
            b"general.architecture" => {
                ensure!(
                    kind == 8 && !short_string(&mut reader)?.is_empty(),
                    "Invalid GGUF architecture"
                );
                architecture = true;
            }
            b"general.type" => {
                ensure!(
                    kind == 8 && short_string(&mut reader)? == b"model",
                    "Expected a GGUF model"
                );
            }
            b"general.file_type" => {
                ensure!(kind == 4, "Invalid GGUF file type");
                metadata.quantization = file_type(read_u32(&mut reader)?);
            }
            b"general.size_label" if kind == 8 => {
                metadata.parameter_size = String::from_utf8(short_string(&mut reader)?)
                    .ok()
                    .filter(|label| crate::recipe::valid_text(label));
            }
            b"split.no" | b"split.count" => {
                ensure!(kind == 2, "Invalid GGUF split field type");
                let field = if key == b"split.no" {
                    &mut number
                } else {
                    &mut count
                };
                let mut bytes = [0; 2];
                reader.read_exact(&mut bytes)?;
                ensure!(
                    field.replace(u16::from_le_bytes(bytes) as usize).is_none(),
                    "Duplicate GGUF split field"
                );
            }
            b"split.tensors.count" => {
                ensure!(
                    kind == 5 && total.is_none(),
                    "Invalid GGUF split tensor count"
                );
                let value = read_u32(&mut reader)? as i32;
                ensure!(value > 0, "Invalid GGUF split tensor count");
                total = Some(value as u64);
            }
            _ => skip_value(&mut reader, kind)?,
        }
    }
    // Only the first shard carries the architecture and tokenizer.
    ensure!(index != 0 || architecture, "Missing GGUF architecture");
    if parts == 1 {
        ensure!(
            count.unwrap_or(1) <= 1 && number.unwrap_or(0) == 0,
            "Expected a single GGUF model"
        );
    } else {
        ensure!(
            number == Some(index) && count == Some(parts) && total.is_some(),
            "GGUF shard metadata does not match the filename"
        );
    }
    // Each tensor descriptor needs at least a name length, rank, type and offset.
    let consumed = MAX_METADATA - reader.limit();
    ensure!(
        tensors <= size.saturating_sub(consumed) / 24,
        "Truncated GGUF tensor table"
    );
    Ok((metadata, tensors, total))
}

fn read_u32(reader: &mut impl Read) -> Result<u32> {
    let mut bytes = [0; 4];
    reader.read_exact(&mut bytes)?;
    Ok(u32::from_le_bytes(bytes))
}

fn read_u64(reader: &mut impl Read) -> Result<u64> {
    let mut bytes = [0; 8];
    reader.read_exact(&mut bytes)?;
    Ok(u64::from_le_bytes(bytes))
}

fn short_string(reader: &mut impl Read) -> Result<Vec<u8>> {
    let length = read_u64(reader)?;
    ensure!(length <= 65535, "GGUF metadata key or name is too long");
    let mut bytes = vec![0; length as usize];
    reader.read_exact(&mut bytes)?;
    Ok(bytes)
}

// Skip tokenizer arrays and other unused metadata without allocating their contents.
fn skip_value(reader: &mut impl BufRead, kind: u32) -> Result<()> {
    let (kind, count) = if kind == 9 {
        (read_u32(reader)?, read_u64(reader)?)
    } else {
        (kind, 1)
    };
    let width = match kind {
        0 | 1 | 7 => 1,
        2 | 3 => 2,
        4..=6 => 4,
        10..=12 => 8,
        8 => {
            for _ in 0..count {
                let length = read_u64(reader)?;
                skip(reader, length)?;
            }
            return Ok(());
        }
        _ => bail!("Unsupported GGUF metadata type {kind}"),
    };
    skip(
        reader,
        count
            .checked_mul(width)
            .context("Invalid GGUF array size")?,
    )
}

fn skip(reader: &mut impl BufRead, mut length: u64) -> Result<()> {
    while length > 0 {
        let bytes = length.min(reader.fill_buf()?.len() as u64);
        ensure!(bytes > 0, "Truncated or oversized GGUF metadata");
        reader.consume(bytes as usize);
        length -= bytes;
    }
    Ok(())
}

// Common llama_ftype values from llama.cpp's include/llama.h. A file can
// mix tensor types. Leave unknown formats and group sizes unspecified.
fn file_type(value: u32) -> Option<Quantization> {
    let (bits, method) = match value {
        2 => (4, "Q4_0"),
        3 => (4, "Q4_1"),
        7 => (8, "Q8_0"),
        8 => (5, "Q5_0"),
        9 => (5, "Q5_1"),
        10 => (2, "Q2_K"),
        11 => (3, "Q3_K_S"),
        12 => (3, "Q3_K_M"),
        13 => (3, "Q3_K_L"),
        14 => (4, "Q4_K_S"),
        15 => (4, "Q4_K_M"),
        16 => (5, "Q5_K_S"),
        17 => (5, "Q5_K_M"),
        18 => (6, "Q6_K"),
        _ => return None,
    };
    Some(Quantization {
        bits: Some(bits),
        method: Some(method.into()),
        group_size: None,
    })
}

#[cfg(test)]
pub(crate) fn fixture() -> Vec<u8> {
    shard_fixture(0, 1, 1)
}

#[cfg(test)]
pub(crate) fn shard_fixture(index: u16, count: u16, total: u32) -> Vec<u8> {
    fn string(bytes: &mut Vec<u8>, value: &str) {
        bytes.extend((value.len() as u64).to_le_bytes());
        bytes.extend(value.as_bytes());
    }
    let mut bytes = b"GGUF\x03\0\0\0".to_vec();
    bytes.extend(1u64.to_le_bytes());
    let mut fields = if index == 0 { 5u64 } else { 1 };
    if count > 1 {
        fields += 2;
    }
    bytes.extend(fields.to_le_bytes());
    if index == 0 {
        string(&mut bytes, "general.architecture");
        bytes.extend(8u32.to_le_bytes());
        string(&mut bytes, "qwen3");
        string(&mut bytes, "general.size_label");
        bytes.extend(8u32.to_le_bytes());
        string(&mut bytes, "600M");
        string(&mut bytes, "tokenizer.ggml.tokens");
        bytes.extend(9u32.to_le_bytes());
        bytes.extend(8u32.to_le_bytes());
        bytes.extend(2u64.to_le_bytes());
        string(&mut bytes, "a");
        string(&mut bytes, "b");
        string(&mut bytes, "general.file_type");
        bytes.extend(4u32.to_le_bytes());
        bytes.extend(7u32.to_le_bytes());
    }
    string(&mut bytes, "split.count");
    bytes.extend(2u32.to_le_bytes());
    bytes.extend(count.to_le_bytes());
    if count > 1 {
        string(&mut bytes, "split.no");
        bytes.extend(2u32.to_le_bytes());
        bytes.extend(index.to_le_bytes());
        string(&mut bytes, "split.tensors.count");
        bytes.extend(5u32.to_le_bytes());
        bytes.extend(total.to_le_bytes());
    }
    bytes.resize(if count == 1 { 256 } else { 320 }, 0);
    bytes
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{fs, os::unix::fs::symlink};

    #[test]
    fn rejects_truncation_undeclared_splits_oversized_lengths_and_symlinks() {
        let home = tempfile::tempdir().unwrap();
        let file = home.path().join("model.gguf");
        let bytes = fixture();
        let check = |bytes: &[u8]| {
            fs::write(&file, bytes).unwrap();
            inspect(home.path(), &["model.gguf".into()])
        };
        let metadata = check(&bytes).unwrap();
        assert_eq!(metadata.parameter_size.as_deref(), Some("600M"));
        assert_eq!(
            metadata.quantization.unwrap().method.as_deref(),
            Some("Q8_0")
        );
        for length in [0, 8, 24, 56, 128] {
            assert!(check(&bytes[..length]).is_err());
        }
        let mut corrupt = bytes.clone();
        corrupt[24..32].copy_from_slice(&u64::MAX.to_le_bytes());
        assert!(check(&corrupt).is_err());
        let mut split = bytes.clone();
        let key = b"split.count";
        let offset = split.windows(key.len()).position(|s| s == key).unwrap();
        split[offset + key.len() + 4] = 2;
        assert!(check(&split).is_err());
        check(&bytes).unwrap();
        let link = home.path().join("link.gguf");
        symlink(file, &link).unwrap();
        assert!(inspect(home.path(), &["link.gguf".into()]).is_err());
    }

    #[test]
    fn split_headers_must_agree_with_the_filenames_and_tensor_total() {
        let home = tempfile::tempdir().unwrap();
        let dir = home.path();
        let paths = files("model-00001-of-00002.gguf").unwrap();
        let first = dir.join(&paths[0]);
        let second = dir.join(&paths[1]);
        fs::write(&first, shard_fixture(0, 2, 2)).unwrap();
        assert!(inspect(dir, &paths).is_err());
        symlink(&first, &second).unwrap();
        assert!(inspect(dir, &paths).is_err());
        fs::remove_file(&second).unwrap();
        for invalid in [
            fixture(),
            shard_fixture(0, 2, 2),
            shard_fixture(1, 3, 2),
            shard_fixture(1, 2, 3),
        ] {
            fs::write(&second, invalid).unwrap();
            assert!(inspect(dir, &paths).is_err());
        }
        fs::write(&second, shard_fixture(1, 2, 2)).unwrap();
        assert_eq!(
            inspect(dir, &paths).unwrap().parameter_size.as_deref(),
            Some("600M")
        );
        fs::write(&first, shard_fixture(0, 2, 3)).unwrap();
        fs::write(&second, shard_fixture(1, 2, 3)).unwrap();
        assert!(inspect(dir, &paths).is_err());
    }
}
