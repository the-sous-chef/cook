//! Run with cargo test --test mlx_vlm -- --ignored --nocapture
#![cfg(all(target_os = "macos", target_arch = "aarch64"))]

#[path = "support/real.rs"]
mod real;
#[path = "support/weights.rs"]
mod weights;

use anyhow::Result;
use real::{Cook, rss_kib};
use serde_json::{Value, json};
use std::{os::unix::fs::PermissionsExt, time::Duration};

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
    assert_eq!(socket.metadata()?.permissions().mode() & 0o777, 0o600);
    let private = reqwest::Client::builder()
        .no_proxy()
        .unix_socket(socket.clone())
        .timeout(Duration::from_secs(5))
        .build()?;
    let request = json!({
        "model":name,"messages":[{"role":"user","content":[{"type":"text","text":prompt}]}],
        "max_completion_tokens":64,"temperature":0.0,"reasoning_effort":"none"
    });
    let direct = private
        .post("http://engine/v1/chat/completions")
        .json(&request)
        .send()
        .await?;
    assert_eq!(direct.status(), reqwest::StatusCode::UNAUTHORIZED);
    let api = reqwest::Client::builder()
        .no_proxy()
        .timeout(Duration::from_secs(90))
        .build()?;
    let url = format!("http://127.0.0.1:{}/v1/chat/completions", cook.port);
    for (field, value) in [
        (
            "messages",
            json!([{"role":"user","content":[{"type":"image_url","image_url":{"url":"file:///dev/null"}}]}]),
        ),
        ("max_completion_tokens", json!(32768)),
        ("tools", json!([])),
        ("n", json!(2)),
    ] {
        let mut invalid = request.clone();
        invalid[field] = value;
        let response = api.post(&url).json(&invalid).send().await?;
        assert_eq!(response.status(), reqwest::StatusCode::BAD_REQUEST);
    }
    let mut streaming = request.clone();
    streaming["stream"] = json!(true);
    streaming["stream_options"] = json!({"include_usage":true});
    let stream = api
        .post(&url)
        .json(&streaming)
        .send()
        .await?
        .error_for_status()?
        .text()
        .await?;
    assert!(stream.ends_with("data: [DONE]\n\n"));
    let chunks = stream
        .lines()
        .filter_map(|line| line.strip_prefix("data: "))
        .filter(|line| *line != "[DONE]")
        .map(serde_json::from_str::<Value>)
        .collect::<Result<Vec<_>, _>>()?;
    assert!(
        chunks
            .iter()
            .all(|c| c["model"] == name && c["object"] == "chat.completion.chunk")
    );
    assert!(
        chunks
            .iter()
            .any(|c| c["choices"][0]["delta"]["content"] == "4")
    );
    assert!(
        chunks
            .iter()
            .any(|c| c["choices"][0]["finish_reason"] == "stop")
    );
    assert!(
        chunks.last().unwrap()["usage"]["total_tokens"]
            .as_u64()
            .unwrap()
            > 0
    );
    let mut limited = request.clone();
    limited["max_completion_tokens"] = json!(1);
    let truncated: Value = api
        .post(&url)
        .json(&limited)
        .send()
        .await?
        .error_for_status()?
        .json()
        .await?;
    assert_eq!(truncated["choices"][0]["finish_reason"], "length");
    assert_eq!(truncated["usage"]["completion_tokens"], 1);
    let mut reasoning = request;
    reasoning["reasoning_effort"] = json!("low");
    reasoning["max_completion_tokens"] = json!(512);
    let reply: Value = api
        .post(url)
        .json(&reasoning)
        .send()
        .await?
        .error_for_status()?
        .json()
        .await?;
    let message = &reply["choices"][0]["message"];
    assert_eq!(message["content"].as_str().unwrap().trim(), "4");
    assert!(message["reasoning_content"].is_string());
    cook.check(&["down", name]).await?;
    assert!(!socket.exists());
    cook.check(&["up", name]).await?;
    cook.check(&["rm", name]).await?;
    assert!(!snapshot.exists() && !socket.exists());
    assert!(!home.join("external-hf").exists());
    cook.check(&["stop"]).await?;
    Ok(())
}
