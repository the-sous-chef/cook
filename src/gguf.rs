//! Read the GGUF v3 metadata needed by Cook. Leave tensor loading to llama.cpp.
//! https://github.com/ggml-org/ggml/blob/master/docs/gguf.md
use std::{
    io::{BufRead, BufReader, Read},
    path::Path,
};

use anyhow::{Context, Result, bail, ensure};

use crate::{history::Quantization, security};

const MAX_METADATA: u64 = 128 * 1024 * 1024;

#[derive(Default)]
pub(crate) struct Metadata {
    pub quantization: Option<Quantization>,
    pub parameter_size: Option<String>,
}

pub(crate) fn inspect(path: &Path) -> Result<Metadata> {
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
            b"split.count" => {
                let mut count = [0; 2];
                reader.read_exact(&mut count)?;
                ensure!(
                    kind == 2 && u16::from_le_bytes(count) <= 1,
                    "Split GGUF models are unsupported"
                );
            }
            _ => skip_value(&mut reader, kind)?,
        }
    }
    ensure!(architecture, "Missing GGUF architecture");
    // Each tensor descriptor needs at least a name length, rank, type and offset.
    let consumed = MAX_METADATA - reader.limit();
    ensure!(
        tensors <= size.saturating_sub(consumed) / 24,
        "Truncated GGUF tensor table"
    );
    Ok(metadata)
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
    fn string(bytes: &mut Vec<u8>, value: &str) {
        bytes.extend((value.len() as u64).to_le_bytes());
        bytes.extend(value.as_bytes());
    }
    let mut bytes = b"GGUF\x03\0\0\0".to_vec();
    bytes.extend(1u64.to_le_bytes());
    bytes.extend(5u64.to_le_bytes());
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
    string(&mut bytes, "split.count");
    bytes.extend(2u32.to_le_bytes());
    bytes.extend(1u16.to_le_bytes());
    bytes.resize(256, 0);
    bytes
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{fs, os::unix::fs::symlink};

    #[test]
    fn rejects_truncation_split_models_oversized_lengths_and_symlinks() {
        let home = tempfile::tempdir().unwrap();
        let file = home.path().join("model.gguf");
        let bytes = fixture();
        let check = |bytes: &[u8]| {
            fs::write(&file, bytes).unwrap();
            inspect(&file)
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
        assert!(inspect(&link).is_err());
    }
}
