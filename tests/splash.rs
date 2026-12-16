//! Run with cargo test --test splash -- --ignored --nocapture
#![cfg(all(target_os = "macos", target_arch = "aarch64"))]

#[path = "support/real.rs"]
mod real;

use anyhow::{Context, Result, ensure};
use real::{Cook, rss_kib};
use serde_json::{Value, json};
use std::{
    fs,
    os::unix::fs::PermissionsExt,
    path::Path,
    process::Command,
    time::{Duration, Instant},
};

async fn catalog(cook: &Cook, active: Option<&str>) -> Result<()> {
    let models: Vec<Value> = serde_json::from_str(&cook.check(&["models", "--json"]).await?)?;
    assert_eq!(models.len(), 2);
    for (name, engine) in [("qwen4", "splash"), ("lfm3", "vllm-metal")] {
        let entry = models
            .iter()
            .find(|m| m["name"] == name)
            .context("Missing model")?;
        assert_eq!(entry["engine"], engine);
        assert_eq!(entry["loaded"], active == Some(name));
    }
    Ok(())
}

async fn gateway(cook: &Cook, pid: i32) -> Result<()> {
    let socket = cook.home.path().join("engine.sock");
    assert_eq!(socket.metadata()?.permissions().mode() & 0o777, 0o600);
    // Inspect only the Splash server that owns this test's private socket.
    let listeners = Command::new("/usr/sbin/lsof")
        .args(["-nP", "-a", "-p", &pid.to_string(), "-iTCP", "-sTCP:LISTEN"])
        .output()?;
    ensure!(
        listeners.status.code() == Some(1)
            && listeners.stdout.is_empty()
            && listeners.stderr.is_empty(),
        "Unexpected Splash TCP listener or lsof error: {listeners:?}"
    );
    let private = reqwest::Client::builder()
        .no_proxy()
        .unix_socket(socket)
        .timeout(Duration::from_secs(5))
        .build()?;
    let direct = private.get("http://engine/v1/models").send().await?;
    assert_eq!(direct.status(), reqwest::StatusCode::UNAUTHORIZED);
    let client = reqwest::Client::builder()
        .no_proxy()
        .timeout(Duration::from_secs(120))
        .build()?;
    let response: Value = client
        .post(format!(
            "http://127.0.0.1:{}/v1/chat/completions",
            cook.port
        ))
        .json(
            &json!({"model":"qwen4","messages":[{"role":"user","content":"Say hello"}],
            "reasoning_effort":"none","max_tokens":128}),
        )
        .send()
        .await?
        .error_for_status()?
        .json()
        .await?;
    assert_eq!(response["model"], "qwen4");
    let text = response["choices"][0]["message"]["content"]
        .as_str()
        .context("No chat text")?;
    ensure!(!text.trim().is_empty(), "Missing chat response");
    Ok(())
}

#[tokio::test]
#[ignore = "runs real Splash and vLLM-Metal inference, downloads about 34 GB of weights"]
async fn macos_splash_and_lfm3() -> Result<()> {
    let cook = Cook::new()?;
    let home = cook.home.path();
    let recipe: toml::Value = toml::from_str(include_str!("../cookbooks/models/qwen4.toml"))?;
    let snapshot = |source: &toml::Value| {
        Path::new("models")
            .join(source["id"].as_str().unwrap())
            .join(source["revision"].as_str().unwrap())
    };
    let main = home.join(snapshot(&recipe["model"]));
    let draft = home.join(snapshot(&recipe["draft"]));
    // Optionally clone already downloaded weights for repeated hardware tests.
    // Cook still fetches metadata and creates the manifests in the fresh home.
    if let Some(seed) = std::env::var_os("COOK_TEST_HOME") {
        let lfm: toml::Value = toml::from_str(include_str!("../cookbooks/models/lfm3.toml"))?;
        for model in [&recipe["model"], &recipe["draft"], &lfm["model"]] {
            let path = snapshot(model);
            let source = Path::new(&seed).join(&path);
            if !source.try_exists()? {
                continue;
            }
            let destination = home.join(path);
            fs::create_dir_all(&destination)?;
            for file in fs::read_dir(source)? {
                let file = file?;
                if file.file_type()?.is_file()
                    && file.path().extension().is_some_and(|s| s == "safetensors")
                {
                    ensure!(
                        Command::new("/bin/cp")
                            .arg("-c")
                            .arg(file.path())
                            .arg(&destination)
                            .status()?
                            .success(),
                        "Cannot clone model weights"
                    );
                }
            }
        }
    }
    cook.check(&["pull", "qwen4"]).await?;
    assert!(!home.join("runtimes").exists());
    let manifests = || -> Result<_> {
        Ok((
            main.join("complete.json").metadata()?.modified()?,
            draft.join("complete.json").metadata()?.modified()?,
        ))
    };
    let cached = manifests()?;
    cook.check(&["pull", "lfm3"]).await?;
    catalog(&cook, None).await?;
    let controller = cook.peer("control.sock").await?;
    let mut peak = 0;
    let mut engine = None;
    for thinking in ["false", "true"] {
        let started = Instant::now();
        let args = ["up", "qwen4", "Say hello", "--thinking", thinking];
        let prompt = cook.check(&args);
        tokio::pin!(prompt);
        let answer = loop {
            tokio::select! {
                result = &mut prompt => break result?,
                _ = tokio::time::sleep(Duration::from_millis(500)) => {
                    peak = peak.max(rss_kib(controller)?);
                }
            }
        };
        eprintln!(
            "Qwen4 thinking {thinking} in {:.2?}: {answer:?}",
            started.elapsed()
        );
        ensure!(
            !answer.trim().is_empty()
                && answer.ends_with('\n')
                && !answer.contains("<think>")
                && !answer.contains("</think>"),
            "Expected visible text only"
        );
        let pid = cook.peer("engine.sock").await?;
        assert_eq!(*engine.get_or_insert(pid), pid);
    }
    eprintln!("Splash sampled peak RSS {} MiB", peak / 1024);
    let pid = engine.unwrap();
    gateway(&cook, pid).await?;
    catalog(&cook, Some("qwen4")).await?;
    cook.check(&["down", "qwen4"]).await?;
    assert!(!home.join("engine.sock").exists());
    assert_ne!(unsafe { libc::kill(-pid, 0) }, 0);
    catalog(&cook, None).await?;
    let reply = cook.check(&["up", "lfm3", "Say hello"]).await?;
    assert!(!reply.trim().is_empty());
    catalog(&cook, Some("lfm3")).await?;
    cook.check(&["down", "lfm3"]).await?;
    cook.check(&["up", "qwen4"]).await?;
    catalog(&cook, Some("qwen4")).await?;
    assert_eq!(manifests()?, cached);
    cook.check(&["stop"]).await?;
    cook.check(&["rm", "qwen4"]).await?;
    assert!(!main.exists() && !draft.exists());
    assert!(!home.join("external-hf").exists());
    Ok(())
}
