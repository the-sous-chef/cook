//! Run one Apple Silicon test at a time, e.g.
//! cargo test --test litert_lm qwen4_q2 -- --ignored --nocapture
#![cfg(all(target_os = "macos", target_arch = "aarch64"))]

#[path = "support/real.rs"]
mod real;
#[path = "support/text_chat.rs"]
mod text_chat;
#[path = "support/weights.rs"]
mod weights;

use anyhow::Result;
use real::{Cook, rss_kib};
use serde_json::Value;

#[tokio::test]
#[ignore = "downloads the 22 GB LiteRT-LM package and runs Q2 on Metal"]
async fn qwen4_q2() -> Result<()> {
    exercise(
        "qwen4-litert-q2",
        include_str!("../cookbooks/models/qwen4/qwen4-litert-q2.toml"),
    )
    .await
}

#[tokio::test]
#[ignore = "downloads the 26.8 GB LiteRT-LM package and runs Q3 on Metal"]
async fn qwen4_q3() -> Result<()> {
    exercise(
        "qwen4-litert-q3",
        include_str!("../cookbooks/models/qwen4/qwen4-litert-q3.toml"),
    )
    .await
}

async fn exercise(name: &str, recipe: &str) -> Result<()> {
    let cook = Cook::new()?;
    let home = cook.home.path();
    let recipe: toml::Value = toml::from_str(recipe)?;
    let snapshot = weights::seed(home, &recipe["model"])?;
    cook.check(&["pull", name]).await?;
    assert!(!home.join("runtimes").exists());
    let catalog: Value = serde_json::from_str(&cook.check(&["models", "--json"]).await?)?;
    let entry = &catalog[0];
    assert_eq!(entry["engine"], "litert-lm");
    assert_eq!(entry["context_length"], 32768);
    assert_eq!(
        entry["recipe_quantization"],
        recipe["model"]["metadata"]["quantization"]
            .as_str()
            .unwrap()
    );
    assert_eq!(
        entry["size_bytes"].as_i64(),
        recipe["requirements"]["disk-bytes"].as_integer()
    );
    assert_eq!(entry["file"], recipe["model"]["file"].as_str().unwrap());

    let prompt = "What is 2+2? Output only the digit.";
    let answer = cook
        .check(&["up", name, prompt, "--thinking", "false"])
        .await?;
    assert!(answer.contains('4') && !answer.contains("think>"));
    let socket = home.join("e0.sock");
    let pid = cook.peer("e0.sock").await?;
    eprintln!(
        "Cook and LiteRT-LM RSS {} MiB",
        rss_kib(cook.peer("control.sock").await?)? / 1024
    );
    text_chat::check(&cook, name, prompt).await?;
    assert_eq!(pid, cook.peer("e0.sock").await?);
    cook.check(&["down", name]).await?;
    assert!(!socket.exists());
    cook.check(&["up", name]).await?;
    cook.check(&["rm", name]).await?;
    assert!(!socket.exists() && !snapshot.exists());
    cook.check(&["stop"]).await?;
    Ok(())
}
