//! Shared API contract for the two embedded text chat workers.
use std::{os::unix::fs::PermissionsExt, time::Duration};

use anyhow::Result;
use serde_json::{Value, json};

use super::real::Cook;

pub async fn check(cook: &Cook, name: &str, prompt: &str) -> Result<()> {
    let socket = cook.home.path().join("e0.sock");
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
    reasoning["max_completion_tokens"] = json!(1024);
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
    Ok(())
}
