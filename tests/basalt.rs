//! Run on Linux with a supported Blackwell GPU and CUDA 13 cuBLAS.
#[path = "support/real.rs"]
mod real;

use anyhow::{Result, ensure};
use real::{Cook, rss_kib};
use serde_json::{Value, json};
use std::{os::unix::fs::PermissionsExt, time::Duration};

#[tokio::test]
#[ignore = "downloads a 34.4 GB Basalt pack and runs real Blackwell inference on Linux"]
async fn linux_blackwell_qwen4() -> Result<()> {
    ensure!(
        cfg!(target_os = "linux"),
        "This test needs Linux and an NVIDIA Blackwell GPU"
    );
    let cook = Cook::new()?;
    let home = cook.home.path();
    let model = "qwen4-basalt";
    let socket = home.join("e0.sock");
    cook.check(&["pull", model]).await?;
    assert!(!home.join("runtimes").exists());
    let catalog: Value = serde_json::from_str(&cook.check(&["models", "--json"]).await?)?;
    assert_eq!(catalog[0]["engine"], "basalt");
    assert_eq!(catalog[0]["parameter_size"], "35B");
    assert_eq!(catalog[0]["quantization"]["method"], "NVFP4");
    assert_eq!(catalog[0]["size_bytes"], 34384266513u64);
    let mut engine = None;
    for thinking in ["false", "true"] {
        let answer = cook
            .check(&[
                "up",
                model,
                "What is 2 + 2? Reply with one digit.",
                "--thinking",
                thinking,
            ])
            .await?;
        assert!(answer.contains('4'), "Unexpected answer: {answer:?}");
        assert!(!answer.contains("<think>") && !answer.contains("</think>"));
        let pid = cook.peer("e0.sock").await?;
        assert_eq!(*engine.get_or_insert(pid), pid);
    }
    assert_eq!(socket.metadata()?.permissions().mode() & 0o777, 0o600);
    eprintln!(
        "Controller and worker RSS: {} MiB",
        rss_kib(cook.peer("control.sock").await?)? / 1024
    );
    let request = json!({"model":model,"messages":[{"role":"user","content":"Say hello"}],
        "stream":true,"max_tokens":64,"reasoning_effort":"none"});
    let direct = reqwest::Client::builder()
        .no_proxy()
        .unix_socket(socket.clone())
        .timeout(Duration::from_secs(5))
        .build()?
        .post("http://engine/v1/chat/completions")
        .json(&request)
        .send()
        .await?;
    assert_eq!(direct.status(), reqwest::StatusCode::UNAUTHORIZED);
    let text = reqwest::Client::builder()
        .no_proxy()
        .timeout(Duration::from_secs(120))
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
    assert!(text.contains("chat.completion.chunk") && text.contains("data: [DONE]"));
    cook.check(&["down", model]).await?;
    assert!(!socket.exists());
    assert_ne!(unsafe { libc::kill(-engine.unwrap(), 0) }, 0);
    cook.check(&["up", model]).await?;
    let reloaded = cook.peer("e0.sock").await?;
    cook.check(&["rm", model]).await?;
    assert!(!socket.exists() && !home.join("models/jesdga").exists());
    assert_ne!(unsafe { libc::kill(-reloaded, 0) }, 0);
    cook.check(&["stop"]).await?;
    Ok(())
}
