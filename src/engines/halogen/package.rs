//! The HT4 checkpoint, lookup table, MTP head and tokenizer form one snapshot.
//! Some tokenizer files are ordinary Git blobs without Hub LFS digests.
use std::{io::Read, path::Path};

use anyhow::{Context, Result, ensure};
use sha2::{Digest, Sha256};

use crate::{artifacts::basename, recipe::Source, security};

pub(super) const CHECKPOINT: &str = "qwen4-35b-a3b-ht4.hgn";

struct Part {
    name: &'static str,
    size: u64,
    sha256: &'static str,
    hgn_id: Option<&'static str>,
}

const PARTS: &[Part] = &[
    Part {
        name: "qwen4-35b-a3b-drafter-v2.hgn",
        size: 510_166_272,
        sha256: "db6da154237b1f6e4b33234ac9cbc62bc2052389c6d99ce3b0fdbefbc42b5d2c",
        hgn_id: Some("qwen4-35b-a3b-head-drafter-q4-c5"),
    },
    Part {
        name: "qwen4-35b-a3b-ht4-ngram.hgn",
        size: 20_480_459_136,
        sha256: "a26a3cbd62b7fcf0c2a0ce612c73485d309ba390118e48eee01bdc6549f84ec0",
        hgn_id: Some("qwen4-35b-a3b-ht4-ngram"),
    },
    Part {
        name: "qwen4-35b-a3b-ht4.hgn",
        size: 18_395_858_880,
        sha256: "77fe2562e9003e52ec0029a947a90f110a2f6f758ff49c0d8d30be1b2827bab4",
        hgn_id: Some("qwen4-35b-a3b-ht4"),
    },
    Part {
        name: "tokenizer/chat_template.jinja",
        size: 11_897,
        sha256: "33d8fe1cbc49b3320af4afe54b00b9cb14dbf26745e2284fa601bbf46eb958e0",
        hgn_id: None,
    },
    Part {
        name: "tokenizer/generation_config.json",
        size: 201,
        sha256: "fd7aeda4b1c5c23c80381ab32a06bde66a1da9a0266a3ae75eff7395c83a09fc",
        hgn_id: None,
    },
    Part {
        name: "tokenizer/merges.txt",
        size: 3_600_846,
        sha256: "c816d8f77053cf52c4e3f7eca130460b3f6cc72c1eac31bb0251db38a86a75dd",
        hgn_id: None,
    },
    Part {
        name: "tokenizer/tokenizer.json",
        size: 13_305_274,
        sha256: "acfb8b5f1aefe5b6705cb33f4bd82e0525efcd6c26658f26a15397696983262e",
        hgn_id: None,
    },
    Part {
        name: "tokenizer/tokenizer_config.json",
        size: 8_645,
        sha256: "316eca8075beddb07a7b31357de252d0a208b9e550d44ec723459e46c8dafda9",
        hgn_id: None,
    },
    Part {
        name: "tokenizer/vocab.json",
        size: 6_970_804,
        sha256: "af00aa80af1c7596b813f6f4123ffc70791aeafcf903f66dc5506cf8d93b7b42",
        hgn_id: None,
    },
];

pub(crate) fn files(source: &Source) -> Result<Vec<String>> {
    ensure!(
        source.id == "peonist-ai/halogen-qwen4-35b-a3b-ht4"
            && source.revision == "7f2bb081a66371ef5704935ff3b52880bd935895"
            && source.file.as_deref() == Some(CHECKPOINT),
        "Halogen requires the pinned Qwen4 HT4 package"
    );
    Ok(PARTS.iter().map(|p| p.name.to_owned()).collect())
}

fn part(name: &str) -> Result<&'static Part> {
    PARTS
        .iter()
        .find(|p| p.name == name)
        .context("Unknown Halogen artifact")
}

pub(crate) fn digest(name: &str) -> Result<(u64, &'static str)> {
    let part = part(name)?;
    Ok((part.size, part.sha256))
}

pub(crate) fn check_file(snapshot: &Path, name: &str) -> Result<()> {
    let part = part(name)?;
    let mut file = security::open_readonly(&snapshot.join(basename(name)))?
        .with_context(|| format!("Missing Halogen artifact {name}"))?;
    ensure!(file.metadata()?.len() == part.size, "Wrong size for {name}");
    if let Some(id) = part.hgn_id {
        // Check identity and layout on reuse without re-hashing 39 GB at startup.
        let mut header = [0; 104];
        file.read_exact(&mut header)?;
        check_header(&header, id, part.size).with_context(|| format!("Invalid {name}"))?;
    } else {
        let mut hash = Sha256::new();
        std::io::copy(&mut file, &mut hash)?;
        ensure!(
            format!("{:x}", hash.finalize()) == part.sha256,
            "Invalid Halogen tokenizer file {name}"
        );
    }
    Ok(())
}

fn check_header(header: &[u8; 104], id: &str, size: u64) -> Result<()> {
    let word = |i| u64::from_le_bytes(header[i..i + 8].try_into().unwrap());
    let count = u32::from_le_bytes(header[8..12].try_into().unwrap());
    ensure!(
        &header[..8] == b"HGN1\x02\0\0\0"
            && count > 0
            && word(16) == 104
            && word(24) >= 104 + u64::from(count) * 160
            && word(24) < size
            && word(32) == size
            && header[40..].split(|b| *b == 0).next() == Some(id.as_bytes()),
        "Expected {id} HGN1 v2 header"
    );
    Ok(())
}

pub(super) fn check(snapshot: &Path) -> Result<()> {
    for part in PARTS {
        check_file(snapshot, part.name)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn checks_hgn_identity_and_offsets_on_reuse() -> Result<()> {
        let mut header = [0; 104];
        header[..8].copy_from_slice(b"HGN1\x02\0\0\0");
        header[8] = 1;
        header[16] = 104;
        header[24..32].copy_from_slice(&320_u64.to_le_bytes());
        let table = part("qwen4-35b-a3b-ht4-ngram.hgn")?;
        header[32..40].copy_from_slice(&table.size.to_le_bytes());
        let id = table.hgn_id.unwrap();
        header[40..40 + id.len()].copy_from_slice(id.as_bytes());
        check_header(&header, id, table.size)?;
        assert!(check_header(&header, id, table.size - 1).is_err());
        for offset in [0, 4, 8, 16, 25, 40] {
            let mut invalid = header;
            invalid[offset] = 0;
            assert!(check_header(&invalid, id, table.size).is_err());
        }
        Ok(())
    }

    #[test]
    fn requires_the_matching_tokenizer() -> Result<()> {
        let temp = tempfile::tempdir()?;
        let name = "tokenizer/generation_config.json";
        assert!(check_file(temp.path(), name).is_err());
        security::write(&temp.path().join(basename(name)), &" ".repeat(201))?;
        assert!(check_file(temp.path(), name).is_err());
        Ok(())
    }
}
