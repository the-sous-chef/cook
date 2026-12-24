//! Read the section table and metadata only. Basalt loads the embedded weights.
//! https://github.com/jesdga95/basalt/blob/v0.10.0/tools/model_file.py
use std::{
    io::{Read, Seek, SeekFrom},
    path::Path,
};

use anyhow::{Context, Result, ensure};
use serde::Deserialize;
use sha2::{Digest, Sha256};

use crate::{history::Quantization, security};

const HEADER: usize = 64;
const TABLE: usize = 64 << 10;
const ENTRY: usize = 128;
const MAX_METADATA: u64 = 128 << 20;

#[derive(Deserialize)]
struct Metadata {
    format: String,
    version: u32,
    gguf_kv: Model,
    checkpoint: Option<Checkpoint>,
}

#[derive(Deserialize)]
struct Model {
    #[serde(rename = "general.architecture")]
    architecture: String,
}

#[derive(Deserialize)]
struct Checkpoint {
    experts: Option<Experts>,
}

#[derive(Deserialize)]
struct Experts {
    format: String,
}

pub(crate) fn inspect(path: &Path) -> Result<Option<Quantization>> {
    let mut file = security::open_readonly(path)?.context("Missing Basalt pack")?;
    let size = file.metadata()?.len();
    let mut header = vec![0; TABLE];
    file.read_exact(&mut header)
        .context("Truncated Basalt header")?;
    ensure!(
        &header[..8] == b"BASALTMF"
            && header[8..12] == 2u32.to_le_bytes()
            && header[24..26] == [0, 0],
        "Expected a single-file Basalt v2 pack"
    );
    let entries = u32::from_le_bytes(header[12..16].try_into()?) as usize;
    ensure!(
        entries > 0
            && entries <= (TABLE - HEADER) / ENTRY
            && u64::from_le_bytes(header[16..24].try_into()?) == size,
        "Invalid Basalt pack size or section count"
    );
    let mut meta = None;
    let mut weights = false;
    for entry in header[HEADER..].as_chunks::<ENTRY>().0.iter().take(entries) {
        let name = entry[..64].split(|&c| c == 0).next().unwrap();
        let offset = u64::from_le_bytes(entry[64..72].try_into()?);
        let len = u64::from_le_bytes(entry[72..80].try_into()?);
        ensure!(
            entry[112] == 0 && offset >= TABLE as u64 && offset <= size && len <= size - offset,
            "Invalid Basalt section bounds"
        );
        match name {
            b"meta" => {
                ensure!(
                    meta.is_none() && (1..=MAX_METADATA).contains(&len),
                    "Invalid Basalt metadata section"
                );
                meta = Some((offset, len, &entry[80..112]));
            }
            b"dense" if len > 0 => weights = true,
            _ => {}
        }
    }
    ensure!(weights, "Missing Basalt dense weights");
    let (offset, len, digest) = meta.context("Missing Basalt metadata")?;
    file.seek(SeekFrom::Start(offset))?;
    let mut bytes = vec![0; len as usize];
    file.read_exact(&mut bytes)?;
    ensure!(
        &Sha256::digest(&bytes)[..] == digest,
        "Basalt metadata checksum mismatch"
    );
    let meta: Metadata = serde_json::from_slice(&bytes).context("Invalid Basalt metadata")?;
    ensure!(
        meta.format == "basalt" && meta.version == 2 && !meta.gguf_kv.architecture.is_empty(),
        "Invalid Basalt model metadata"
    );
    Ok(meta
        .checkpoint
        .and_then(|c| c.experts)
        .filter(|e| crate::recipe::valid_text(&e.format))
        .map(|e| Quantization {
            method: Some(e.format.to_ascii_uppercase()),
            bits: None,
            group_size: None,
        }))
}

#[cfg(test)]
pub(crate) fn fixture() -> Vec<u8> {
    let meta = br#"{"format":"basalt","version":2,"gguf_kv":{"general.architecture":"qwen4exp"},"checkpoint":{"experts":{"format":"nvfp4"}}}"#;
    let mut bytes = vec![0; TABLE + 1];
    bytes[..8].copy_from_slice(b"BASALTMF");
    bytes[8] = 2;
    bytes[12] = 2;
    bytes[HEADER..HEADER + 5].copy_from_slice(b"dense");
    bytes[HEADER + 64..HEADER + 72].copy_from_slice(&(TABLE as u64).to_le_bytes());
    bytes[HEADER + 72] = 1;
    let i = HEADER + ENTRY;
    bytes[i..i + 4].copy_from_slice(b"meta");
    bytes[i + 64..i + 72].copy_from_slice(&(TABLE as u64 + 1).to_le_bytes());
    bytes[i + 72..i + 80].copy_from_slice(&(meta.len() as u64).to_le_bytes());
    bytes[i + 80..i + 112].copy_from_slice(&Sha256::digest(meta));
    bytes.extend(meta);
    let len = bytes.len() as u64;
    bytes[16..24].copy_from_slice(&len.to_le_bytes());
    bytes
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{fs, os::unix::fs::symlink};

    #[test]
    fn pack_checks_size_metadata_and_bounds_without_loading_weights() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("model.basalt");
        let check = |bytes: &[u8]| {
            fs::write(&path, bytes).unwrap();
            inspect(&path)
        };
        let bytes = fixture();
        assert_eq!(
            check(&bytes).unwrap().unwrap().method.as_deref(),
            Some("NVFP4")
        );
        assert!(check(&bytes[..TABLE - 1]).is_err());
        assert!(check(&bytes[..bytes.len() - 1]).is_err());
        for offset in [
            0,
            8,
            13,
            24,
            25,
            HEADER,
            HEADER + 71,
            HEADER + 112,
            HEADER + ENTRY + 79,
            HEADER + ENTRY + 80,
            bytes.len() - 1,
        ] {
            let mut corrupt = bytes.clone();
            corrupt[offset] ^= 0xff;
            assert!(check(&corrupt).is_err(), "offset {offset}");
        }
        check(&bytes).unwrap();
        let link = dir.path().join("link.basalt");
        symlink(&path, &link).unwrap();
        assert!(inspect(&link).is_err());
    }
}
