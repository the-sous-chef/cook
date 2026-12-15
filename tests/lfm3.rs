//! Run with cargo test --test lfm3 -- --ignored --nocapture
#![cfg(all(target_os = "macos", target_arch = "aarch64"))]

use std::{
    fs,
    net::TcpListener,
    os::unix::fs::PermissionsExt,
    process::{Command, Stdio},
    time::{Duration, Instant},
};

use anyhow::{Context, Result, ensure};
use serde_json::{Value, json};
use tempfile::TempDir;
use tokio::{io::AsyncWriteExt, net::UnixStream};

struct Cook {
    home: TempDir,
    port: u16,
}

impl Cook {
    fn new() -> Result<Self> {
        let home = tempfile::Builder::new()
            .prefix("cook-lfm3-")
            .permissions(fs::Permissions::from_mode(0o700))
            .tempdir_in("/tmp")?;
        let port = TcpListener::bind("127.0.0.1:0")?.local_addr()?.port();
        eprintln!("Testing {} on port {port}", home.path().display());
        Ok(Self { home, port })
    }

    fn command(&self, args: &[&str]) -> Command {
        let mut command = Command::new(env!("CARGO_BIN_EXE_cook"));
        command
            .args(args)
            .env("COOK_HOME", self.home.path())
            .env("HF_HOME", self.home.path().join("external-hf"))
            .env("HF_HUB_CACHE", self.home.path().join("external-hf/hub"))
            .env("COOK_PORT", self.port.to_string());
        command
    }

    async fn check(&self, args: &[&str]) -> Result<String> {
        let mut command = tokio::process::Command::from(self.command(args));
        command.kill_on_drop(true);
        let output = if args.last() == Some(&"-") {
            let mut child = command
                .stdin(Stdio::piped())
                .stdout(Stdio::piped())
                .stderr(Stdio::piped())
                .spawn()?;
            child.stdin.take().unwrap().write_all(b"Say hello").await?;
            child.wait_with_output().await?
        } else {
            command.output().await?
        };
        if !output.status.success() {
            let log = fs::read_to_string(self.home.path().join("lfm3.log")).unwrap_or_default();
            anyhow::bail!(
                "cook {args:?}: {}\n{}",
                String::from_utf8_lossy(&output.stderr),
                log.lines()
                    .skip(log.lines().count().saturating_sub(20))
                    .collect::<Vec<_>>()
                    .join("\n")
            );
        }
        Ok(String::from_utf8(output.stdout)?)
    }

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

    async fn peer(&self, socket: &str) -> Result<i32> {
        UnixStream::connect(self.home.path().join(socket))
            .await?
            .peer_cred()?
            .pid()
            .context("Missing socket peer PID")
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
        self.peer("engine.sock").await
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

impl Drop for Cook {
    fn drop(&mut self) {
        // Also stop the detached controller on a failed assertion.
        if self.home.path().join("control.sock").exists() {
            let _ = self.command(&["stop"]).output();
        }
    }
}

// Each worker launched by Cook leads a separate process group. Sample RSS
// across those groups and the controller, without reading command lines.
fn rss_kib(controller: i32) -> Result<u64> {
    let output = Command::new("ps")
        .args(["-axo", "ppid=,pgid=,rss="])
        .output()?;
    ensure!(output.status.success(), "Cannot sample process memory");
    let table = String::from_utf8(output.stdout)?;
    let mut rows = Vec::new();
    for line in table.lines() {
        let mut fields = line.split_whitespace();
        let ppid: i32 = fields.next().context("Missing parent PID")?.parse()?;
        let group: i32 = fields.next().context("Missing process group")?.parse()?;
        let rss: u64 = fields.next().context("Missing RSS")?.parse()?;
        rows.push((ppid, group, rss));
    }
    let mut groups = vec![controller];
    for &(ppid, group, _) in &rows {
        if ppid == controller {
            groups.push(group);
        }
    }
    Ok(rows
        .iter()
        .filter(|(_, group, _)| groups.contains(group))
        .map(|row| row.2)
        .sum())
}

#[tokio::test]
#[ignore = "runs real LFM3 inference and may download model weights and a Python runtime"]
async fn macos_lfm3() -> Result<()> {
    let recipe: toml::Value = toml::from_str(include_str!("../cookbooks/models/lfm3.toml"))?;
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
        "cookbooks/models/lfm3.toml, vLLM {}, vLLM-Metal {}, {} at {}",
        recipe["runtime"]["vllm"]["version"],
        recipe["runtime"]["vllm-metal"]["version"],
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
    assert!(!home.join("engine.sock").exists());
    assert_ne!(
        unsafe { libc::kill(-engine, 0) },
        0,
        "Engine still running after down"
    );
    cook.check(&["up", "lfm3"]).await?;
    cook.chat().await?;
    assert_eq!(manifest.metadata()?.modified()?, cached);
    let restarted = cook.peer("engine.sock").await?;
    cook.check(&["stop"]).await?;
    assert!(!home.join("control.sock").exists() && !home.join("engine.sock").exists());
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
    assert!(!home.join("engine.sock").exists());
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
    assert!(!pull.home.path().join("engine.sock").exists());
    pull.check(&["stop"]).await?;

    // Removal must work even with a damaged manifest.
    fs::write(manifest, "bad manifest")?;
    let failed = pull.command(&["up", "lfm3", "Say hello"]).output()?;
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
