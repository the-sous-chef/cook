//! Check the section directory without loading tensors or installing Python.
//! https://github.com/google-ai-edge/LiteRT-LM/blob/main/schema/core/litertlm_header_schema.fbs
use std::{io::Read, path::Path};

use anyhow::{Context, Result, ensure};

use crate::security;

pub(super) fn check(path: &Path) -> Result<()> {
    let file = security::open_readonly(path)?.context("Missing LiteRT-LM package")?;
    let size = file.metadata()?.len();
    inspect(file, size).context("Invalid LiteRT-LM package")
}

fn inspect(mut file: impl Read, size: u64) -> Result<()> {
    let mut prefix = [0; 32];
    file.read_exact(&mut prefix)?;
    ensure!(
        &prefix[..8] == b"LITERTLM" && prefix[8..12] == 1u32.to_le_bytes(),
        "Expected LiteRT-LM v1"
    );
    let end = u64::from_le_bytes(prefix[24..].try_into()?);
    ensure!(
        (36..=16 * 1024 * 1024).contains(&end) && end < size,
        "Invalid header size"
    );
    let mut data = vec![0; end as usize - prefix.len()];
    file.read_exact(&mut data)?;
    let header = Header(&data);
    let root = header.pointer(0)?;
    let sections = header.pointer(header.field(root, 1)?)?;
    let vector = header.pointer(header.field(sections, 0)?)?;
    let count = u32::from_le_bytes(header.bytes(vector)?);
    ensure!((1..=4096).contains(&count), "Invalid section count");
    let mut previous = end;
    let (mut model, mut tokenizer, mut metadata) = (false, false, false);
    for i in 1..=count as usize {
        let section = header.pointer(vector + i * 4)?;
        let start = u64::from_le_bytes(header.bytes(header.field(section, 1)?)?);
        let stop = u64::from_le_bytes(header.bytes(header.field(section, 2)?)?);
        ensure!(
            previous <= start && start < stop && stop <= size,
            "Invalid section bounds"
        );
        previous = stop;
        match header.bytes(header.field(section, 3)?)? {
            [3] => model = true,         // TFLiteModel
            [4 | 6] => tokenizer = true, // SentencePiece or compressed HF tokenizer
            [5] => metadata = true,      // LlmMetadataProto
            _ => {}
        }
    }
    ensure!(
        model && tokenizer && metadata,
        "Expected a model, tokenizer and LLM metadata"
    );
    Ok(())
}

// Read only the fixed fields above from the little-endian FlatBuffer. Table
// offsets are signed because the writer can reuse an earlier vtable.
struct Header<'a>(&'a [u8]);

impl Header<'_> {
    fn bytes<const N: usize>(&self, at: usize) -> Result<[u8; N]> {
        self.0
            .get(at..)
            .and_then(|s| s.first_chunk())
            .copied()
            .context("Truncated header")
    }

    fn pointer(&self, at: usize) -> Result<usize> {
        let offset = u32::from_le_bytes(self.bytes(at)?) as usize;
        ensure!(
            offset >= 4 && offset < self.0.len().saturating_sub(at),
            "Invalid offset"
        );
        Ok(at + offset)
    }

    fn field(&self, table: usize, index: usize) -> Result<usize> {
        let back = i32::from_le_bytes(self.bytes(table)?);
        let vtable = table
            .checked_add_signed(-(back as isize))
            .context("Invalid vtable")?;
        let len = u16::from_le_bytes(self.bytes(vtable)?) as usize;
        let slot = 4 + index * 2;
        ensure!(slot + 2 <= len, "Missing field");
        let offset = u16::from_le_bytes(self.bytes(vtable + slot)?) as usize;
        ensure!(offset >= 4, "Missing field");
        Ok(table + offset)
    }
}

#[cfg(test)]
pub(super) fn fixture() -> Vec<u8> {
    // Minimal directory with three one-byte sections. The model contents
    // are deliberately opaque to the downloader.
    let mut file = vec![0; 171];
    file[..8].copy_from_slice(b"LITERTLM");
    file[8] = 1;
    file[24] = 168;
    let h = &mut file[32..];
    h[0] = 12;
    h[4..12].copy_from_slice(&[8, 0, 8, 0, 0, 0, 4, 0]); // root
    h[12] = 8;
    h[16] = 12;
    h[20..26].copy_from_slice(&[6, 0, 8, 0, 4, 0]); // SectionMetadata
    h[28] = 8;
    h[32] = 4;
    h[36] = 3;
    h[52..64].copy_from_slice(&[12, 0, 24, 0, 0, 0, 8, 0, 16, 0, 4, 0]);
    for (i, kind) in [5, 6, 3].into_iter().enumerate() {
        let pos = 64 + i * 24;
        h[40 + i * 4] = (pos - (40 + i * 4)) as u8;
        h[pos] = (pos - 52) as u8;
        h[pos + 4] = kind;
        h[pos + 8] = 168 + i as u8;
        h[pos + 16] = 169 + i as u8;
    }
    file
}

#[test]
fn rejects_truncation_invalid_offsets_and_missing_tokenizer() {
    let bytes = fixture();
    let check = |b: &[u8]| inspect(b, b.len() as u64);
    check(&bytes).unwrap();
    for len in 0..bytes.len() {
        assert!(check(&bytes[..len]).is_err());
    }
    for at in [0, 8, 24, 32, 44, 68, 72, 96, 104, 112, 124] {
        let mut bad = bytes.clone();
        bad[at..at + 4].fill(255);
        assert!(check(&bad).is_err(), "accepted corruption at {at}");
    }
}
