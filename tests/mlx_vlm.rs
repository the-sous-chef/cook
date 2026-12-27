//! Run with cargo test --test mlx_vlm -- --ignored --nocapture
#![cfg(all(target_os = "macos", target_arch = "aarch64"))]

#[path = "support/real.rs"]
mod real;
#[path = "support/text_chat.rs"]
mod text_chat;
#[path = "support/weights.rs"]
mod weights;

use anyhow::Result;
use real::{Cook, rss_kib};
use serde_json::{Value, json};

#[tokio::test]
#[ignore = "downloads Qwen4 (32 GB) and runs MLX-VLM on Apple Silicon"]
async fn macos_qwen4_mlx() -> Result<()> {
    let cook = Cook::new()?;
    let home = cook.home.path();
    let recipe: toml::Value =
        toml::from_str(include_str!("../cookbooks/models/qwen4/qwen4-mlx.toml"))?;
    let snapshot = weights::seed(home, &recipe["model"])?;
    let name = "qwen4-mlx";
    cook.check(&["pull", name]).await?;
    assert!(!home.join("runtimes").exists());
    assert!(!home.join("models/incoai").exists());
    let catalog: Value = serde_json::from_str(&cook.check(&["models", "--json"]).await?)?;
    let entry = &catalog[0];
    assert_eq!(entry["engine"], "mlx-vlm");
    assert_eq!(entry["context_length"], 32768);
    assert_eq!(entry["quantization"]["bits"], 4);
    assert_eq!(entry["supported_apis"], json!(["chat-completions"]));
    assert_eq!(entry["loaded"], false);
    assert!(entry.get("draft").is_none());

    let prompt = "What is 2 + 2? Output only the digit.";
    let socket = home.join("e0.sock");
    let mut pid = None;
    for thinking in ["false", "true"] {
        let answer = cook
            .check(&["up", name, prompt, "--thinking", thinking])
            .await?;
        assert!(
            answer.contains('4') && !answer.contains("<think>") && !answer.contains("</think>")
        );
        let worker = cook.peer("e0.sock").await?;
        assert_eq!(*pid.get_or_insert(worker), worker);
    }
    eprintln!(
        "Cook and MLX-VLM RSS {} MiB",
        rss_kib(cook.peer("control.sock").await?)? / 1024
    );
    text_chat::check(&cook, name, prompt).await?;
    cook.check(&["down", name]).await?;
    assert!(!socket.exists());
    cook.check(&["up", name]).await?;
    cook.check(&["rm", name]).await?;
    assert!(!snapshot.exists() && !socket.exists());
    assert!(!home.join("external-hf").exists());
    cook.check(&["stop"]).await?;
    Ok(())
}
