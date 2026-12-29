//! Run with cargo test --test lfm3 -- --ignored --nocapture
#![cfg(all(target_os = "macos", target_arch = "aarch64"))]

#[path = "support/real.rs"]
mod real;

use anyhow::{Context, Result, ensure};
use real::{Cook, rss_kib};
use serde_json::{Value, json};
use std::{
    fs,
    process::Command,
    time::{Duration, Instant},
};

impl Cook {
    async fn catalog(&self, loaded: bool, recipe: &toml::Value) -> Result<()> {
        let [model]: [Value; 1] = serde_json::from_str(&self.check(&["models", "--json"]).await?)?;
        assert_eq!(model["name"], "lfm3");
        assert_eq!(model["engine"], "vllm-metal");
        assert_eq!(model["loaded"], loaded);
        assert_eq!(model["source"], recipe["model"]["id"].as_str().unwrap());
        assert_eq!(
            model["revision"],
            recipe["model"]["revision"].as_str().unwrap()
        );
        Ok(())
    }

    async fn prompt(&self, label: &str, prompt: &str) -> Result<i32> {
        let start = Instant::now();
        let answer = self.check(&["up", "lfm3", prompt]).await?;
        eprintln!("{label} in {:.2?}: {answer:?}", start.elapsed());
        ensure!(
            !answer.trim().is_empty() && answer.ends_with('\n'),
            "Missing text answer"
        );
        for diagnostic in [
            "Loading lfm3",
            "Logs:",
            "API key:",
            "is ready at",
            "<think>",
            "</think>",
        ] {
            ensure!(
                !answer.contains(diagnostic),
                "Diagnostic on stdout: {diagnostic}"
            );
        }
        self.peer("e0.sock").await
    }

    async fn chat(&self) -> Result<()> {
        assert!(!self.home.path().join("api-key").exists());
        let response: Value = reqwest::Client::builder()
            .no_proxy()
            .timeout(Duration::from_secs(120))
            .build()?
            .post(format!(
                "http://127.0.0.1:{}/v1/chat/completions",
                self.port
            ))
            .json(&json!({
                "model": "lfm3",
                "messages": [{"role": "user", "content": "Say hello"}],
                "max_tokens": 512
            }))
            .send()
            .await?
            .error_for_status()?
            .json()
            .await?;
        assert_eq!(response["model"], "lfm3");
        let text = response["choices"][0]["message"]["content"]
            .as_str()
            .context("No chat text")?;
        ensure!(!text.trim().is_empty(), "Empty chat response");
        ensure!(
            !text.contains("</think>") && !text.contains("<think>"),
            "Unexpected thinking tags in chat"
        );
        eprintln!("Local chat: {text:?}");
        Ok(())
    }
}

#[tokio::test]
#[ignore = "runs real LFM3 inference and may download model weights and a Python runtime"]
async fn macos_lfm3() -> Result<()> {
    let recipe: toml::Value = toml::from_str(include_str!("../cookbooks/models/lfm3/lfm3.toml"))?;
    let engine: toml::Value = toml::from_str(include_str!("../cookbooks/engines/vllm-metal.toml"))?;
    let runtime = &engine["tool"]["cook"]["runtime"];
    for (program, args) in [
        (
            "sysctl",
            &["-n", "machdep.cpu.brand_string", "hw.memsize"][..],
        ),
        ("sw_vers", &["-productVersion"][..]),
    ] {
        ensure!(
            Command::new(program).args(args).status()?.success(),
            "{program} failed"
        );
    }
    eprintln!(
        "cookbooks/models/lfm3/lfm3.toml, vLLM {}, vLLM-Metal {}, {} at {}",
        runtime["vllm"]["version"],
        runtime["vllm-metal"]["version"],
        recipe["model"]["id"],
        recipe["model"]["revision"]
    );

    let cook = Cook::new()?;
    let first = cook.prompt("First answer", "Say hello");
    tokio::pin!(first);
    let mut controller = None;
    let mut peak = 0;
    let engine = loop {
        tokio::select! {
            result = &mut first => break result?,
            _ = tokio::time::sleep(Duration::from_millis(500)) => {
                if controller.is_none() {
                    controller = cook.peer("control.sock").await.ok();
                }
                if let Some(pid) = controller {
                    peak = peak.max(rss_kib(pid)?);
                }
            }
        }
    };
    assert_eq!(cook.prompt("Second answer", "Say hello").await?, engine);
    peak = peak.max(rss_kib(cook.peer("control.sock").await?)?);
    eprintln!(
        "Same engine PID {engine}, sampled peak RSS {} MiB",
        peak / 1024
    );
    cook.catalog(true, &recipe).await?;
    let home = cook.home.path();
    let snapshot = std::path::Path::new("models")
        .join(recipe["model"]["id"].as_str().unwrap())
        .join(recipe["model"]["revision"].as_str().unwrap());
    let manifest = home.join(&snapshot).join("complete.json");
    assert!(home.join(&snapshot).join(".huggingface").is_dir());
    assert!(!home.join("external-hf").exists());
    let cached = manifest.metadata()?.modified()?;

    cook.check(&["down", "lfm3"]).await?;
    cook.catalog(false, &recipe).await?;
    assert!(!home.join("e0.sock").exists());
    assert_ne!(
        unsafe { libc::kill(-engine, 0) },
        0,
        "Engine still running after down"
    );
    cook.check(&["up", "lfm3"]).await?;
    cook.chat().await?;
    assert_eq!(manifest.metadata()?.modified()?, cached);
    let restarted = cook.peer("e0.sock").await?;
    cook.check(&["stop"]).await?;
    assert!(!home.join("control.sock").exists() && !home.join("e0.sock").exists());
    assert_ne!(
        unsafe { libc::kill(-restarted, 0) },
        0,
        "Worker group still alive"
    );
    let active = cook.prompt("From stdin after restart", "-").await?;
    assert_eq!(manifest.metadata()?.modified()?, cached);
    cook.check(&["remove", "lfm3"]).await?;
    assert_eq!(cook.check(&["models", "--json"]).await?, "[]");
    assert!(home.join("control.sock").exists());
    assert!(!home.join("e0.sock").exists());
    assert_ne!(
        unsafe { libc::kill(-active, 0) },
        0,
        "Worker group still alive after removal"
    );
    assert!(!home.join(&snapshot).exists());
    assert!(!home.join("lfm3.log").exists());
    assert!(!home.join("external-hf").exists());
    assert!(home.join("runtimes").exists());
    cook.check(&["stop"]).await?;

    let pull = Cook::new()?;
    pull.check(&["pull", "lfm3"]).await?;
    pull.catalog(false, &recipe).await?;
    let manifest = pull.home.path().join(&snapshot).join("complete.json");
    assert!(manifest.is_file());
    assert!(!pull.home.path().join("runtimes").exists());
    assert!(!pull.home.path().join("e0.sock").exists());
    pull.check(&["stop"]).await?;

    // Removal must work even with a damaged manifest.
    fs::write(manifest, "bad manifest")?;
    let failed = tokio::process::Command::from(pull.command(&["up", "lfm3", "Say hello"]))
        .output()
        .await?;
    assert!(!failed.status.success() && failed.stdout.is_empty());
    assert!(String::from_utf8_lossy(&failed.stderr).contains("Invalid cached model manifest"));
    pull.check(&["stop"]).await?;
    pull.check(&["rm", "lfm3"]).await?;
    assert_eq!(pull.check(&["models", "--json"]).await?, "[]");
    assert!(!pull.home.path().join(&snapshot).exists());
    assert!(!pull.home.path().join("lfm3.log").exists());
    assert!(!pull.home.path().join("external-hf").exists());
    assert!(!pull.home.path().join("control.sock").exists());
    Ok(())
}
