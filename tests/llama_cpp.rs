//! Run with cargo test --test llama_cpp -- --ignored --nocapture
#![cfg(all(target_os = "macos", target_arch = "aarch64"))]

#[path = "support/real.rs"]
mod real;

use std::{os::unix::fs::PermissionsExt, time::Duration};

use anyhow::Result;
use real::{Cook, rss_kib};
use serde_json::{Value, json};

#[tokio::test]
#[ignore = "downloads Qwen3-0.6B (639 MB) and runs llama.cpp on Apple Silicon"]
async fn macos_llama_cpp() -> Result<()> {
    let cook = Cook::new()?;
    let home = cook.home.path();
    let socket = home.join("e0.sock");
    cook.check(&["pull", "qwen3"]).await?;
    assert!(!home.join("runtimes").exists());
    let models: Value = serde_json::from_str(&cook.check(&["models", "--json"]).await?)?;
    let model = &models[0];
    assert_eq!(model["engine"], "llama.cpp");
    assert_eq!(model["file"], "Qwen3-0.6B-Q8_0.gguf");
    assert_eq!(model["size_bytes"], 639446688);
    assert_eq!(model["quantization"]["method"], "Q8_0");
    assert_eq!(model["loaded"], false);
    let mut engine = None;
    for thinking in ["false", "true"] {
        let answer = cook
            .check(&["up", "qwen3", "Say hello", "--thinking", thinking])
            .await?;
        assert!(!answer.trim().is_empty() && answer.ends_with('\n'));
        assert!(!answer.contains("<think>") && !answer.contains("</think>"));
        let pid = cook.peer("e0.sock").await?;
        assert_eq!(*engine.get_or_insert(pid), pid);
    }
    eprintln!(
        "Cook and llama.cpp RSS {} MiB",
        rss_kib(cook.peer("control.sock").await?)? / 1024
    );
    assert_eq!(socket.metadata()?.permissions().mode() & 0o777, 0o600);
    let private = reqwest::Client::builder()
        .no_proxy()
        .unix_socket(socket.clone())
        .timeout(Duration::from_secs(5))
        .build()?;
    let request = json!({
        "model": "qwen3",
        "messages": [{"role": "user", "content": "Say hello"}],
        "chat_template_kwargs": {"enable_thinking": false},
        "max_tokens": 64,
        "stream": true
    });
    let direct = private
        .post("http://engine/v1/chat/completions")
        .json(&request)
        .send()
        .await?;
    assert_eq!(direct.status(), reqwest::StatusCode::UNAUTHORIZED);
    let stream = reqwest::Client::builder()
        .no_proxy()
        .timeout(Duration::from_secs(30))
        .build()?
        .post(format!(
            "http://127.0.0.1:{}/v1/chat/completions",
            cook.port
        ))
        .json(&request)
        .send()
        .await?
        .error_for_status()?
        .text()
        .await?;
    assert!(stream.contains("chat.completion.chunk") && stream.contains("data: [DONE]"));
    cook.check(&["down", "qwen3"]).await?;
    assert!(!socket.exists());
    cook.check(&["up", "qwen3"]).await?;
    cook.check(&["rm", "qwen3"]).await?;
    assert!(!socket.exists() && !home.join("models/Qwen").exists());
    assert!(home.join("runtimes").exists());
    cook.check(&["stop"]).await?;
    Ok(())
}
