//! Run the ignored test on a native Linux AMD Strix Halo machine.
#[path = "support/real.rs"]
mod real;

use anyhow::{Context, Result, ensure};
use real::{Cook, rss_kib};
use serde_json::{Value, json};
use std::{
    fs,
    os::unix::fs::PermissionsExt,
    path::PathBuf,
    time::{Duration, Instant},
};

const MODEL: &str = "qwen4-halogen";

#[test]
fn unsupported_host_exits_before_downloading() -> Result<()> {
    if cfg!(all(target_os = "linux", target_arch = "x86_64")) {
        return Ok(());
    }
    let cook = Cook::new()?;
    let output = cook.command(&["up", MODEL]).output()?;
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        !output.status.success() && stderr.contains("Strix Halo"),
        "{stderr}"
    );
    assert!(!cook.home.path().join("models/peonist-ai").exists());
    Ok(())
}

fn socket(cook: &Cook) -> Result<PathBuf> {
    let mut sockets = Vec::new();
    for item in fs::read_dir(cook.home.path())? {
        let path = item?.path().join("s");
        if path.exists() {
            sockets.push(path);
        }
    }
    assert_eq!(sockets.len(), 1);
    Ok(sockets.pop().unwrap())
}

#[tokio::test]
#[ignore = "downloads 39.4 GB and runs Qwen4 on native Linux Strix Halo using rootless Podman"]
async fn linux_strix_halo_qwen4() -> Result<()> {
    ensure!(
        cfg!(all(target_os = "linux", target_arch = "x86_64")),
        "Requires native Linux x86-64 on AMD Strix Halo"
    );
    // Use disk space under HOME rather than charging a tmpfs to unified RAM.
    let cook = Cook::new_in(std::env::var_os("HOME").context("Missing HOME")?)?;
    let home = cook.home.path();
    let started = Instant::now();
    cook.check(&["up", MODEL]).await?;
    eprintln!(
        "Cold startup including downloads took {:?}",
        started.elapsed()
    );
    let catalog: Value = serde_json::from_str(&cook.check(&["models", "--json"]).await?)?;
    assert_eq!(catalog[0]["engine"], "halogen");
    assert_eq!(catalog[0]["target"]["gfx"], "gfx1151");
    assert_eq!(catalog[0]["context_length"], 32768);
    assert_eq!(catalog[0]["recipe_quantization"], "HT4");
    assert_eq!(catalog[0]["size_bytes"], 39_410_381_955_u64);
    let path = socket(&cook)?;
    let dir = path.parent().unwrap();
    assert_eq!(dir.metadata()?.permissions().mode() & 0o777, 0o700);
    assert_eq!(path.metadata()?.permissions().mode() & 0o777, 0o600);
    let relay = cook.peer(path.to_str().unwrap()).await?;
    for thinking in ["false", "true"] {
        let answer = cook
            .check(&[
                "up",
                MODEL,
                "What is 2 + 2? Reply with one digit.",
                "--thinking",
                thinking,
            ])
            .await?;
        assert!(
            answer.contains('4') && !answer.contains("think>"),
            "Unexpected answer: {answer:?}"
        );
        assert_eq!(relay, cook.peer(path.to_str().unwrap()).await?);
    }
    eprintln!(
        "Cook process groups (excludes the container) {} MiB RSS",
        rss_kib(cook.peer("control.sock").await?)? / 1024
    );
    let request = json!({"model":MODEL,"messages":[{"role":"user","content":"Say hello"}],
        "stream":true,"max_tokens":64,"reasoning_effort":"none"});
    let direct = reqwest::Client::builder()
        .no_proxy()
        .unix_socket(path.clone())
        .timeout(Duration::from_secs(5))
        .build()?
        .post("http://engine/v1/chat/completions")
        .json(&request)
        .send()
        .await?;
    assert_eq!(direct.status(), reqwest::StatusCode::UNAUTHORIZED);
    let stream = reqwest::Client::builder()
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
    assert!(stream.contains("chat.completion.chunk") && stream.contains("data: [DONE]"));
    cook.check(&["down", MODEL]).await?;
    assert!(!dir.exists());
    assert_ne!(
        unsafe { libc::kill(relay, 0) },
        0,
        "Container survived cook down"
    );
    let reload = Instant::now();
    cook.check(&["up", MODEL]).await?;
    eprintln!("Cached startup took {:?}", reload.elapsed());
    let second = socket(&cook)?;
    let reloaded = cook.peer(second.to_str().unwrap()).await?;
    cook.check(&["rm", MODEL]).await?;
    assert!(!second.exists() && !home.join("models/peonist-ai").exists());
    assert_ne!(
        unsafe { libc::kill(reloaded, 0) },
        0,
        "Container survived cook rm"
    );
    cook.check(&["stop"]).await?;
    Ok(())
}
