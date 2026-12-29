#![cfg(all(target_os = "macos", target_arch = "aarch64"))]

use std::{
    fs,
    net::TcpListener,
    os::{fd::FromRawFd, unix::fs::PermissionsExt},
    path::Path,
    process::{Output, Stdio},
    time::Duration,
};

use tempfile::TempDir;
use tokio::{
    io::AsyncWriteExt,
    process::{Child, Command},
    time::{sleep, timeout},
};

#[path = "support/catalog.rs"]
mod catalog;

struct Fixture {
    registry: String,
    home: TempDir,
    port: u16,
    controller: Child,
}

impl Fixture {
    async fn new() -> Self {
        let fixture = Self::empty().await;
        Self::seed_snapshot(&fixture.cached_snapshot());
        Self::seed_snapshot(
            &fixture
                .home
                .path()
                .join("models/test/another-checkpoint")
                .join("b".repeat(40)),
        );
        fixture
    }

    // Seed finished downloads directly in Cook's snapshot. The next pull
    // validates the artifacts and creates the manifest without network access.
    fn seed_snapshot(snapshot: &Path) {
        fs::create_dir_all(snapshot).unwrap();
        fs::write(
            snapshot.join("config.json"),
            r#"{"model_type":"lfm3","architectures":["Lfm3ForCausalLM"],"max_position_embeddings":262144,"quantization":{"bits":4,"group_size":64,"mode":"affine"}}"#,
        )
        .unwrap();
        for name in [
            "tokenizer.json",
            "tokenizer_config.json",
            "generation_config.json",
            "special_tokens_map.json",
            "added_tokens.json",
            "vocab.json",
        ] {
            fs::write(snapshot.join(name), "{}").unwrap();
        }
        for name in [
            "chat_template.jinja",
            "merges.txt",
            "tokenizer.model",
            "model.safetensors",
        ] {
            fs::write(snapshot.join(name), "fixture artifact").unwrap();
        }
        fs::write(
            snapshot.join("model.safetensors.index.json"),
            r#"{"weight_map":{"weight":"model.safetensors"}}"#,
        )
        .unwrap();
    }

    async fn empty() -> Self {
        let home = tempfile::Builder::new()
            .prefix("cook-test-")
            .permissions(fs::Permissions::from_mode(0o700))
            .tempdir_in("/tmp")
            .unwrap();
        for group in ["lfm3", "small", "shared"] {
            fs::create_dir_all(home.path().join("cookbooks/models").join(group)).unwrap();
        }
        fs::create_dir_all(home.path().join("cookbooks/engines")).unwrap();
        fs::write(
            home.path().join("cookbooks/models/lfm3/lfm3.toml"),
            include_str!("../cookbooks/models/lfm3/lfm3.toml"),
        )
        .unwrap();
        // An HTTP fixture with a child process exercises real process ownership,
        // readiness, concurrent CLI clients, and cancellation without model downloads.
        fs::write(
            home.path().join("engine.py"),
            include_str!("support/engine.py"),
        )
        .unwrap();
        let template = format!(
            "#!/bin/sh\nexec /usr/bin/python3 '{}' \"$@\"\n",
            home.path().join("engine.py").display()
        );
        fs::write(home.path().join("python-template"), template).unwrap();
        let tools = home.path().join("tools");
        fs::create_dir(&tools).unwrap();
        fs::write(tools.join("uv"), include_str!("support/uv.py")).unwrap();
        fs::set_permissions(tools.join("uv"), fs::Permissions::from_mode(0o755)).unwrap();
        let mut command = Command::new(env!("CARGO_BIN_EXE_cook"));
        command
            .args(["start", "--foreground"])
            .env("COOK_HOME", home.path())
            .env("HF_HOME", home.path().join("external-hf"))
            .env("HF_HUB_CACHE", home.path().join("external-hf/hub"))
            .env("PATH", format!("{}:/usr/bin:/bin", tools.display()))
            .env("PYTHONPATH", "/untrusted-python")
            .env("UV_INDEX", "https://untrusted-index.invalid/simple")
            .env("VLLM_PLUGINS", "untrusted-plugin")
            .env("VLLM_API_KEY", "untrusted-key")
            .env("HF_ENDPOINT", "https://untrusted-hub.invalid")
            .env("HF_TOKEN", "download-only-test-token")
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .kill_on_drop(true);
        let log = home.path().join("controller.log");
        let (port, controller) = timeout(Duration::from_secs(10), async {
            'bind: loop {
                let port = TcpListener::bind("127.0.0.1:0")
                    .unwrap()
                    .local_addr()
                    .unwrap()
                    .port();
                let mut controller = command
                    .env("COOK_PORT", port.to_string())
                    .stderr(fs::File::create(&log).unwrap())
                    .spawn()
                    .unwrap();
                // The socket file may exist before the controller is listening.
                while tokio::net::UnixStream::connect(home.path().join("control.sock"))
                    .await
                    .is_err()
                {
                    if controller.try_wait().unwrap().is_some() {
                        // A parallel test can claim the port between bind and spawn.
                        let error = fs::read_to_string(&log).unwrap();
                        assert!(
                            error.contains("is in use"),
                            "Controller failed to start: {error}"
                        );
                        continue 'bind;
                    }
                    sleep(Duration::from_millis(25)).await;
                }
                return (port, controller);
            }
        })
        .await
        .expect("Controller startup timed out");
        Self {
            registry: catalog::start(home.path()).unwrap(),
            home,
            port,
            controller,
        }
    }

    fn command(&self, verb: &str) -> Command {
        // File loads exercise the draft itself, including local file safety checks.
        if matches!(verb, "up" | "load" | "serve" | "run") {
            let mut command = self.client(verb);
            command.arg(self.home.path().join("cookbooks/models/lfm3/lfm3.toml"));
            return command;
        }
        let mut command = self.server_command(verb);
        command.arg("lfm3");
        command
    }

    fn server_command(&self, verb: &str) -> Command {
        let mut command = self.client(verb);
        if matches!(verb, "pull" | "up") {
            command.args(["--url", &self.registry, "--insecure"]);
        }
        command
    }

    fn pull_notice(&self, output: &Output) -> String {
        let warning = format!(
            "Warning: you are trusting a custom recipe source at {}/api/v1/resolve. It can change which weights and runtimes Cook uses.\n",
            self.registry
        );
        String::from_utf8_lossy(&output.stderr)
            .strip_prefix(&warning)
            .expect("expected registry warning")
            .to_owned()
    }

    fn client(&self, verb: &str) -> Command {
        let mut command = Command::new(env!("CARGO_BIN_EXE_cook"));
        command
            .arg(verb)
            .env_remove("COLUMNS")
            .env("COOK_HOME", self.home.path())
            .env("HF_HOME", self.home.path().join("external-hf"))
            .env_remove("HF_TOKEN")
            .env_remove("HF_TOKEN_PATH")
            .env_remove("HUGGING_FACE_HUB_TOKEN")
            .env("HF_HUB_CACHE", self.home.path().join("external-hf/hub"))
            .env("COOK_PORT", self.port.to_string())
            .kill_on_drop(true);
        command
    }

    async fn run(&self, verb: &str) -> Output {
        timeout(Duration::from_secs(20), self.command(verb).output())
            .await
            .unwrap()
            .unwrap()
    }

    async fn remove(&self, name: &str) -> Output {
        self.server_command("remove")
            .arg(name)
            .output()
            .await
            .unwrap()
    }

    fn runtime(&self) -> std::path::PathBuf {
        fs::read_to_string(self.home.path().join("runtime-path"))
            .unwrap()
            .into()
    }

    fn cached_snapshot(&self) -> std::path::PathBuf {
        self.home
            .path()
            .join("models/LiquidAI/LFM3-1.7B-MLX-4bit/91f34088d6946482cbcae11b85d4657093618c34")
    }

    fn add_small_recipe(&self) {
        let mut recipe: toml::Value =
            toml::from_str(include_str!("../cookbooks/models/lfm3/lfm3.toml")).unwrap();
        recipe["model"]["id"] = "test/another-checkpoint".into();
        recipe["model"]["revision"] = "b".repeat(40).into();
        fs::write(
            self.home.path().join("cookbooks/models/small/small.toml"),
            toml::to_string(&recipe).unwrap(),
        )
        .unwrap();
    }

    fn alias(&self, name: &str) {
        let group = self.home.path().join("cookbooks/models").join(name);
        fs::create_dir_all(&group).unwrap();
        fs::write(
            group.join(format!("{name}.toml")),
            include_str!("../cookbooks/models/lfm3/lfm3.toml"),
        )
        .unwrap();
    }

    async fn up(&self, name: &str) -> Output {
        timeout(
            Duration::from_secs(20),
            self.server_command("up").arg(name).output(),
        )
        .await
        .unwrap()
        .unwrap()
    }

    async fn catalog(&self) -> Vec<serde_json::Value> {
        let output = self
            .server_command("models")
            .arg("--json")
            .output()
            .await
            .unwrap();
        assert!(output.status.success(), "{output:?}");
        serde_json::from_slice(&output.stdout).unwrap()
    }

    async fn loaded(&self) -> Vec<String> {
        let mut names = self
            .catalog()
            .await
            .iter()
            .filter(|m| m["loaded"] == true)
            .map(|m| m["name"].as_str().unwrap().to_owned())
            .collect::<Vec<_>>();
        names.sort();
        names
    }

    fn block_download(&self) -> fs::File {
        let lock = fs::File::create(self.cached_snapshot().join("download.lock")).unwrap();
        fs2::FileExt::try_lock_exclusive(&lock).unwrap();
        lock.set_permissions(fs::Permissions::from_mode(0o644))
            .unwrap();
        lock
    }

    async fn watch_pull(&self) -> tokio::io::Lines<tokio::io::BufReader<tokio::net::UnixStream>> {
        use tokio::io::{AsyncBufReadExt, BufReader};
        let mut stream = tokio::net::UnixStream::connect(self.home.path().join("control.sock"))
            .await
            .unwrap();
        stream
            .write_all(b"{\"model\":{\"model\":\"lfm3\",\"action\":\"pull\",\"progress\":true}}\n")
            .await
            .unwrap();
        let mut lines = BufReader::new(stream).lines();
        let first = timeout(Duration::from_secs(5), lines.next_line())
            .await
            .unwrap()
            .unwrap()
            .unwrap();
        assert_eq!(first, r#"{"progress":"Checking lfm3..."}"#);
        lines
    }

    async fn finish(mut self) {
        assert!(self.run("down").await.status.success());
        unsafe {
            libc::kill(self.controller.id().unwrap() as i32, libc::SIGTERM);
        }
        timeout(Duration::from_secs(15), self.controller.wait())
            .await
            .unwrap()
            .unwrap();
        assert!(!self.home.path().join("control.sock").exists());
    }

    async fn expired(&mut self) {
        let status = timeout(Duration::from_secs(10), self.controller.wait())
            .await
            .expect("Cook did not exit after its idle timeout")
            .unwrap();
        assert!(status.success());
        assert!(!self.home.path().join("control.sock").exists());
        assert!(!self.home.path().join("e0.sock").exists());
        assert!(TcpListener::bind(("127.0.0.1", self.port)).is_ok());
        assert!(
            fs::read_to_string(self.home.path().join("controller.log"))
                .unwrap()
                .contains("idle timeout reached")
        );
        if self.home.path().join("engine.pid").exists() {
            let engine = pid(&self.home.path().join("engine.pid"));
            let worker = pid(&self.home.path().join("worker.pid"));
            wait_for(|| !alive(engine) && !alive(worker)).await;
        }
    }
}

impl Drop for Fixture {
    fn drop(&mut self) {
        if let Some(pid) = self.controller.id() {
            unsafe {
                libc::kill(pid as i32, libc::SIGTERM);
            }
        }
        if let Ok(pid) = fs::read_to_string(self.home.path().join("engine.pid")) {
            unsafe {
                libc::kill(-pid.trim().parse::<i32>().unwrap(), libc::SIGKILL);
            }
        }
    }
}

async fn wait_for(condition: impl Fn() -> bool) {
    timeout(Duration::from_secs(10), async {
        while !condition() {
            sleep(Duration::from_millis(25)).await;
        }
    })
    .await
    .unwrap();
}

fn pid(path: &Path) -> i32 {
    fs::read_to_string(path).unwrap().trim().parse().unwrap()
}

fn alive(pid: i32) -> bool {
    unsafe { libc::kill(pid, 0) == 0 }
}

#[tokio::test]
async fn prompted_up_ttl_stops_cook_and_its_process_group_without_removing_cached_models() {
    let mut fixture = Fixture::new().await;
    let output = fixture
        .command("up")
        .args(["hello", "--ttl", "1s"])
        .output()
        .await
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert_eq!(output.stdout, b"reply: hello\n");
    let snapshot = fixture.cached_snapshot().join("complete.json");
    assert!(snapshot.exists());
    // A later client without an override must preserve the configured TTL.
    assert!(fixture.run("load").await.status.success());
    fixture.expired().await;
    assert!(snapshot.exists());
}

#[tokio::test]
async fn serve_ttl_does_not_expire_during_model_startup() {
    let mut fixture = Fixture::new().await;
    fs::write(fixture.home.path().join("not-ready"), "").unwrap();
    let starting = fixture
        .command("serve")
        .args(["--ttl", "1s"])
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    wait_for(|| fixture.home.path().join("engine.pid").exists()).await;
    sleep(Duration::from_millis(1500)).await;
    assert!(alive(fixture.controller.id().unwrap() as i32));
    assert!(alive(pid(&fixture.home.path().join("engine.pid"))));
    fs::remove_file(fixture.home.path().join("not-ready")).unwrap();
    let output = timeout(Duration::from_secs(10), starting.wait_with_output())
        .await
        .unwrap()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    fixture.expired().await;
}

#[tokio::test]
async fn start_ttl_applies_without_a_model_and_invalid_cli_ttls_fail_before_loading() {
    let mut fixture = Fixture::new().await;
    for verb in ["up", "serve", "load", "run"] {
        let mut command = fixture.command(verb);
        if verb == "up" {
            command.arg("hello");
        }
        let output = command.args(["--ttl", "-1"]).output().await.unwrap();
        assert!(!output.status.success());
        assert!(!fixture.home.path().join("syncs").exists());
    }
    let output = fixture
        .server_command("start")
        .args(["--ttl", "1s"])
        .output()
        .await
        .unwrap();
    assert!(output.status.success());
    fixture.expired().await;
}

#[tokio::test]
async fn api_ttl_waits_for_generation_and_complete_streams() {
    let mut fixture = Fixture::new().await;
    assert!(fixture.run("load").await.status.success());
    let client = reqwest::Client::builder().no_proxy().build().unwrap();
    let base = format!("http://127.0.0.1:{}", fixture.port);
    let response = client
        .post(format!("{base}/v1/chat/completions"))
        .header("x-cook-ttl", "1s")
        .header("x-test-delay", "1.5")
        .send()
        .await
        .unwrap();
    assert_eq!(response.status(), 200);
    response.bytes().await.unwrap();
    for path in ["/v1/chat/completions", "/v1/messages"] {
        let mut response = client
            .post(format!("{base}{path}"))
            .header("x-test-stream", "1")
            .send()
            .await
            .unwrap();
        assert_eq!(response.status(), 200);
        assert!(
            response
                .chunk()
                .await
                .unwrap()
                .unwrap()
                .starts_with(b"event: message_start")
        );
        sleep(Duration::from_millis(1500)).await;
        assert!(alive(fixture.controller.id().unwrap() as i32));
        fs::write(fixture.home.path().join("release-stream"), "").unwrap();
        assert!(
            response
                .bytes()
                .await
                .unwrap()
                .starts_with(b"event: message_stop")
        );
        fs::remove_file(fixture.home.path().join("release-stream")).unwrap();
    }
    fixture.expired().await;
}

#[tokio::test]
async fn api_ttl_starts_when_a_streaming_client_disconnects() {
    let mut fixture = Fixture::new().await;
    assert!(fixture.run("load").await.status.success());
    let mut response = reqwest::Client::builder()
        .no_proxy()
        .build()
        .unwrap()
        .post(format!("http://127.0.0.1:{}/v1/messages", fixture.port))
        .header("x-cook-ttl", "1s")
        .header("x-test-stream", "1")
        .send()
        .await
        .unwrap();
    assert_eq!(response.status(), 200);
    response.chunk().await.unwrap().unwrap();
    drop(response);
    // The engine is still waiting for release-stream. Losing the HTTP client
    // must release its activity guard so expiry can clean up that process.
    fixture.expired().await;
}

#[tokio::test]
async fn api_ttl_is_validated_and_private_and_monitoring_does_not_renew_it() {
    let mut fixture = Fixture::new().await;
    assert!(
        fixture
            .command("load")
            .args(["--ttl", "1s"])
            .output()
            .await
            .unwrap()
            .status
            .success()
    );
    let client = reqwest::Client::builder().no_proxy().build().unwrap();
    let base = format!("http://127.0.0.1:{}", fixture.port);
    let endpoint = format!("{base}/v1/messages");
    let response = client
        .post(&endpoint)
        .header("x-cook-ttl", "0")
        .send()
        .await
        .unwrap();
    assert_eq!(response.status(), 200);
    let echoed: serde_json::Value = response.json().await.unwrap();
    assert!(
        echoed["headers"]
            .as_object()
            .unwrap()
            .keys()
            .all(|name| !name.eq_ignore_ascii_case("x-cook-ttl"))
    );
    sleep(Duration::from_millis(1500)).await;
    assert!(alive(fixture.controller.id().unwrap() as i32));
    for value in ["bad", "-1", "1.5m", "18446744073709551615h"] {
        let response = client
            .post(&endpoint)
            .header("x-cook-ttl", value)
            .send()
            .await
            .unwrap();
        assert_eq!(response.status(), 400);
        assert_eq!(
            response.json::<serde_json::Value>().await.unwrap()["type"],
            "error"
        );
    }
    assert_eq!(
        client
            .post(&endpoint)
            .header("x-cook-ttl", "0")
            .header("x-cook-ttl", "1s")
            .send()
            .await
            .unwrap()
            .status(),
        400
    );
    let response = client
        .post(&endpoint)
        .header("x-cook-ttl", "1s")
        .send()
        .await
        .unwrap();
    assert_eq!(response.status(), 200);
    response.bytes().await.unwrap();
    timeout(Duration::from_secs(5), async {
        while fixture.home.path().join("control.sock").exists() {
            // Monitoring, disallowed origins and malformed TTLs
            // may renew the idle timer or turn it off.
            for path in ["/health", "/models", "/v1/models"] {
                let _ = client
                    .get(format!("{base}{path}"))
                    .header("x-cook-ttl", "0")
                    .send()
                    .await;
            }
            let _ = client
                .post(&endpoint)
                .header("Origin", "https://untrusted.invalid")
                .header("x-cook-ttl", "0")
                .send()
                .await;
            let _ = client
                .post(&endpoint)
                .header("x-cook-ttl", "0")
                .header("x-cook-ttl", "1s")
                .send()
                .await;
            sleep(Duration::from_millis(100)).await;
        }
    })
    .await
    .expect("monitoring or rejected requests kept Cook alive");
    fixture.expired().await;
}

#[tokio::test]
async fn up_without_a_prompt_only_loads_even_with_an_open_pipe() {
    let fixture = Fixture::new().await;
    let mut child = fixture
        .command("up")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    let pipe = child.stdin.take().unwrap();
    let output = timeout(Duration::from_secs(10), child.wait_with_output())
        .await
        .unwrap()
        .unwrap();
    drop(pipe);
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(String::from_utf8_lossy(&output.stdout).contains("lfm3 is ready"));
    let requests = fs::read_to_string(fixture.home.path().join("requests.jsonl")).unwrap();
    assert!(!requests.contains("/v1/chat/completions"));
    fixture.finish().await;
}

#[tokio::test]
async fn up_generates_once_from_argument_or_stdin_and_reuses_the_loaded_model() {
    let fixture = Fixture::new().await;
    let prompt = "Say hello, 世界!\nKeep the whitespace.  ";
    let mut first = fixture
        .command("up")
        .arg(prompt)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    // An argument must take precedence even while stdin is still open.
    let unused_stdin = first.stdin.take().unwrap();
    let first = timeout(Duration::from_secs(20), first.wait_with_output())
        .await
        .unwrap()
        .unwrap();
    drop(unused_stdin);
    assert!(
        first.status.success(),
        "{}",
        String::from_utf8_lossy(&first.stderr)
    );
    assert_eq!(
        String::from_utf8(first.stdout).unwrap(),
        format!("reply: {prompt}\n")
    );
    assert!(first.stderr.is_empty());
    let engine = pid(&fixture.home.path().join("engine.pid"));
    assert!(alive(engine));

    let mut second = fixture
        .command("up")
        .arg("-")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    second
        .stdin
        .take()
        .unwrap()
        .write_all(b"Second prompt.\n")
        .await
        .unwrap();
    let second = timeout(Duration::from_secs(20), second.wait_with_output())
        .await
        .unwrap()
        .unwrap();
    assert!(
        second.status.success(),
        "{}",
        String::from_utf8_lossy(&second.stderr)
    );
    assert_eq!(second.stdout, b"reply: Second prompt.\n");
    assert_eq!(
        fs::read_to_string(fixture.home.path().join("launches")).unwrap(),
        "start\n"
    );
    assert_eq!(pid(&fixture.home.path().join("engine.pid")), engine);

    let requests: Vec<serde_json::Value> =
        fs::read_to_string(fixture.home.path().join("requests.jsonl"))
            .unwrap()
            .lines()
            .map(|line| serde_json::from_str(line).unwrap())
            .filter(|request: &serde_json::Value| request["path"] == "/v1/chat/completions")
            .collect();
    assert_eq!(requests.len(), 2);
    for (request, prompt) in requests.iter().zip([prompt, "Second prompt.\n"]) {
        assert_eq!(request["method"], "POST");
        let body: serde_json::Value =
            serde_json::from_str(request["body"].as_str().unwrap()).unwrap();
        assert_eq!(
            body,
            serde_json::json!({
                "model": "lfm3", "messages": [{"role": "user", "content": prompt}],
                "stream": false, "n": 1,
            })
        );
    }
    fixture.finish().await;
}

#[tokio::test]
async fn selected_recipe_controls_the_engine_request_logs_and_catalog() {
    let fixture = Fixture::new().await;
    let home = fixture.home.path();
    fixture.add_small_recipe();

    let pulled = fixture
        .server_command("pull")
        .arg("small")
        .output()
        .await
        .unwrap();
    assert!(
        pulled.status.success(),
        "{}",
        String::from_utf8_lossy(&pulled.stderr)
    );
    assert!(pulled.stdout.is_empty() && fixture.pull_notice(&pulled).is_empty());
    assert!(home.join("small.log").exists());
    assert!(!home.join("lfm3.log").exists());
    assert!(!home.join("runtimes").exists());
    let run = fixture
        .server_command("up")
        .args(["small", "hi", "--ttl", "2m"])
        .output()
        .await
        .unwrap();
    assert_eq!(
        run.stdout,
        b"reply: hi\n",
        "{}",
        String::from_utf8_lossy(&run.stderr)
    );
    let args: Vec<String> =
        serde_json::from_slice(&fs::read(home.join("engine-args.json")).unwrap()).unwrap();
    assert!(
        args.windows(2)
            .any(|args| args == ["--served-model-name", "small"])
    );
    let sent = fs::read_to_string(home.join("requests.jsonl")).unwrap();
    let request: serde_json::Value = serde_json::from_str(sent.lines().last().unwrap()).unwrap();
    let body: serde_json::Value = serde_json::from_str(request["body"].as_str().unwrap()).unwrap();
    assert_eq!(body["model"], "small");

    // Both models fit. Their shared runtime must not collapse their routes.
    let second = fixture.command("up").arg("hi").output().await.unwrap();
    assert!(second.status.success(), "{second:?}");
    assert_eq!(second.stdout, b"reply: hi\n");
    assert!(home.join("e0.sock").exists() && home.join("e1.sock").exists());
    let client = reqwest::Client::builder().no_proxy().build().unwrap();
    let url = format!("http://127.0.0.1:{}/v1/completions", fixture.port);
    for name in ["lfm3", "small"] {
        let response = client
            .post(&url)
            .json(&serde_json::json!({"model":name}))
            .send()
            .await
            .unwrap();
        assert_eq!(response.headers()["x-test-model"], name);
    }
    assert_eq!(
        client
            .post(&url)
            .json(&serde_json::json!({}))
            .send()
            .await
            .unwrap()
            .status(),
        400
    );
    assert_eq!(
        client
            .post(&url)
            .json(&serde_json::json!({"model":"offline"}))
            .send()
            .await
            .unwrap()
            .status(),
        404
    );
    let listing = fixture
        .server_command("models")
        .arg("--json")
        .output()
        .await
        .unwrap();
    let models: Vec<serde_json::Value> = serde_json::from_slice(&listing.stdout).unwrap();
    assert_eq!(models.len(), 2);
    assert!(models.iter().all(|model| model["loaded"] == true));
    assert_eq!(models[0]["name"], "small");
    assert_eq!(models[0]["source"], "test/another-checkpoint");
    assert_eq!(models[0]["loaded"], true);
    assert!(models[0]["last_used"].is_number());
    let runtime = fixture.runtime();

    let down = fixture
        .server_command("down")
        .arg("small")
        .output()
        .await
        .unwrap();
    assert!(down.status.success());
    assert!(!home.join("e0.sock").exists() && home.join("e1.sock").exists());
    assert!(fixture.run("up").await.status.success());
    assert_eq!(fixture.runtime(), runtime);
    let listing = fixture
        .server_command("models")
        .arg("--json")
        .output()
        .await
        .unwrap();
    let models: Vec<serde_json::Value> = serde_json::from_slice(&listing.stdout).unwrap();
    assert_eq!(models[0]["name"], "lfm3");
    assert_eq!(models[0]["loaded"], true);
    assert_eq!(models[1]["name"], "small");
    assert_eq!(models[1]["loaded"], false);
    fixture.finish().await;
}

#[tokio::test]
async fn low_ram_warns_on_stderr_and_does_not_block_the_controller() {
    let fixture = Fixture::new().await;
    let path = fixture.home.path().join("cookbooks/models/lfm3/lfm3.toml");
    let text = fs::read_to_string(&path).unwrap().replace(
        "context-bytes-per-token = 65_536",
        "context-bytes-per-token = 1_000_000_000_000",
    );
    fs::write(path, text).unwrap();
    let log = fixture.home.path().join("lfm3.log");
    let warnings = || {
        fs::read_to_string(&log)
            .unwrap_or_default()
            .matches("Warning: Low RAM")
            .count()
    };
    let pull = fixture.run("pull").await;
    assert!(pull.status.success(), "{pull:?}");
    assert_eq!(warnings(), 0);
    let output = fixture.run("up").await;
    assert!(output.status.success(), "{output:?}");
    assert_eq!(warnings(), 1);
    assert!(!fs::read_to_string(&log).unwrap().contains("Low VRAM"));
    assert!(String::from_utf8_lossy(&output.stderr).contains("Estimated minimum RAM"));
    assert!(!String::from_utf8_lossy(&output.stdout).contains("Warning"));
    for flag in ["--quiet", "-q"] {
        let quiet = fixture.command("up").arg(flag).output().await.unwrap();
        assert!(quiet.status.success(), "{quiet:?}");
        assert!(!String::from_utf8_lossy(&quiet.stderr).contains("Estimated minimum RAM"));
    }
    assert_eq!(
        warnings(),
        1,
        "Reusing an active worker should not warn twice"
    );
    assert!(fixture.run("down").await.status.success());
    let restart = fixture.command("up").arg("--quiet").output().await.unwrap();
    assert!(restart.status.success(), "{restart:?}");
    assert_eq!(
        warnings(),
        2,
        "A new worker rechecks pressure even with --quiet"
    );
    fixture.finish().await;
}

#[tokio::test]
async fn unknown_or_unsafe_model_names_never_fall_back_to_lfm3() {
    use tokio::io::{AsyncBufReadExt, BufReader};

    let fixture = Fixture::empty().await;
    for name in [
        "missing",
        "../lfm3",
        "a/b",
        "controller",
        "vllm-metal",
        "LFM3",
    ] {
        let output = fixture
            .server_command("up")
            .arg(name)
            .output()
            .await
            .unwrap();
        assert!(!output.status.success(), "accepted {name}");
    }
    let mut stream = tokio::net::UnixStream::connect(fixture.home.path().join("control.sock"))
        .await
        .unwrap();
    stream
        .write_all(b"{\"model\":{\"model\":\"../lfm3\",\"action\":\"pull\"}}\n")
        .await
        .unwrap();
    let mut line = String::new();
    BufReader::new(stream).read_line(&mut line).await.unwrap();
    let reply: serde_json::Value = serde_json::from_str(&line).unwrap();
    assert_eq!(reply["ok"], false);
    for path in ["lfm3.log", "models", "runtimes"] {
        assert!(!fixture.home.path().join(path).exists());
    }
    fixture.finish().await;
}

#[tokio::test]
async fn thinking_is_scoped_to_one_prompt_on_the_same_engine() {
    let fixture = Fixture::new().await;
    for value in [Some("true"), Some("false"), None] {
        let mut command = fixture.command("up");
        command.arg("Hello");
        if let Some(value) = value {
            command.args(["--thinking", value]);
        }
        let output = command.output().await.unwrap();
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        assert_eq!(output.stdout, b"reply: Hello\n");
    }
    let requests = fs::read_to_string(fixture.home.path().join("requests.jsonl")).unwrap();
    let bodies: Vec<serde_json::Value> = requests
        .lines()
        .map(|line| serde_json::from_str::<serde_json::Value>(line).unwrap())
        .filter(|request| request["path"] == "/v1/chat/completions")
        .map(|request| serde_json::from_str(request["body"].as_str().unwrap()).unwrap())
        .collect();
    assert_eq!(bodies.len(), 3);
    assert_eq!(bodies[0]["chat_template_kwargs"]["enable_thinking"], true);
    assert_eq!(bodies[1]["chat_template_kwargs"]["enable_thinking"], false);
    assert!(bodies[2].get("chat_template_kwargs").is_none());
    assert_eq!(
        fs::read_to_string(fixture.home.path().join("launches")).unwrap(),
        "start\n"
    );
    fixture.finish().await;
}

#[tokio::test]
async fn up_rejects_blank_prompts_and_missing_stdin_before_loading() {
    let fixture = Fixture::empty().await;
    for prompt in ["-", "", " \n\t"] {
        let output = timeout(
            Duration::from_secs(2),
            fixture
                .command("up")
                .arg(prompt)
                .stdin(Stdio::null())
                .output(),
        )
        .await
        .unwrap()
        .unwrap();
        assert_eq!(output.status.code(), Some(2));
        assert!(output.stdout.is_empty());
        assert_eq!(output.stderr, b"a non-empty prompt is required\n");
    }
    // Explicit stdin must not open an interactive session.
    let (mut master, mut slave) = (-1, -1);
    assert_eq!(
        unsafe {
            libc::openpty(
                &mut master,
                &mut slave,
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                std::ptr::null_mut(),
            )
        },
        0
    );
    let _terminal = unsafe { fs::File::from_raw_fd(master) };
    let stdin = unsafe { fs::File::from_raw_fd(slave) };
    let output = timeout(
        Duration::from_secs(2),
        fixture.command("up").arg("-").stdin(stdin).output(),
    )
    .await
    .unwrap()
    .unwrap();
    assert!(!output.status.success());
    assert!(output.stdout.is_empty());
    assert_eq!(
        output.stderr,
        b"pipe a prompt to 'cook up <model> -' or pass the prompt as an argument\n"
    );
    let thinking = fixture
        .command("up")
        .args(["--thinking", "false"])
        .output()
        .await
        .unwrap();
    assert_eq!(thinking.status.code(), Some(2));
    assert!(String::from_utf8_lossy(&thinking.stderr).contains("<PROMPT>"));
    assert!(!fixture.home.path().join("launches").exists());
    assert!(!fixture.home.path().join("runtimes").exists());
    assert!(!fixture.home.path().join("models").exists());
    fixture.finish().await;
}

#[tokio::test]
async fn run_is_a_hidden_alias_for_up() {
    let fixture = Fixture::new().await;
    let help = fixture.server_command("--help").output().await.unwrap();
    assert!(help.status.success());
    let text = String::from_utf8(help.stdout).unwrap();
    let words: Vec<_> = text.split(|c: char| !c.is_alphanumeric()).collect();
    assert!(words.contains(&"up"));
    assert!(!words.contains(&"run"));
    let output = fixture.command("run").arg("hi").output().await.unwrap();
    assert!(output.status.success());
    assert_eq!(output.stdout, b"reply: hi\n");
    fixture.finish().await;
}

#[tokio::test]
async fn prompted_up_reports_startup_and_inference_errors_only_on_stderr() {
    let fixture = Fixture::new().await;
    fs::write(fixture.home.path().join("fail"), "").unwrap();
    let failed = fixture.command("up").arg("hello").output().await.unwrap();
    assert!(!failed.status.success());
    assert!(failed.stdout.is_empty());
    assert!(String::from_utf8_lossy(&failed.stderr).contains("The engine exited unexpectedly"));
    fs::remove_file(fixture.home.path().join("fail")).unwrap();

    for (status, body, expected) in [
        (
            400,
            r#"{"error":{"message":"native problem"}}"#,
            "native problem",
        ),
        (200, "not json", "invalid text response"),
        (200, r#"{"choices":[]}"#, "contains no text"),
        (
            200,
            r#"{"choices":[{"message":{"content":null}}]}"#,
            "contains no text",
        ),
    ] {
        fs::write(
            fixture.home.path().join("completion-status"),
            status.to_string(),
        )
        .unwrap();
        fs::write(fixture.home.path().join("completion-body"), body).unwrap();
        let output = fixture.command("up").arg("hello").output().await.unwrap();
        assert!(!output.status.success());
        assert!(output.stdout.is_empty());
        assert!(String::from_utf8_lossy(&output.stderr).contains(expected));
    }
    let diagnostics =
        fs::read_to_string(fixture.home.path().join("logs/controller.jsonl")).unwrap();
    assert_eq!(diagnostics.lines().count(), 3);
    for line in diagnostics.lines() {
        let event: serde_json::Value = serde_json::from_str(line).unwrap();
        assert_eq!(event["code"], "invalid_inference_response");
    }
    fixture.finish().await;
}

#[tokio::test]
async fn starts_once_waits_for_health_and_stops_the_process_group() {
    let fixture = Fixture::new().await;
    assert!(fixture.run("down").await.status.success());
    let (first, second) = tokio::join!(fixture.run("up"), fixture.run("up"));
    assert!(
        first.status.success(),
        "{}",
        String::from_utf8_lossy(&first.stderr)
    );
    assert!(second.status.success());
    assert!(String::from_utf8_lossy(&first.stdout).contains("/v1"));
    assert_eq!(
        fs::read_to_string(fixture.home.path().join("launches")).unwrap(),
        "start\n"
    );
    let engine = pid(&fixture.home.path().join("engine.pid"));
    let worker = pid(&fixture.home.path().join("worker.pid"));
    assert!(alive(engine) && alive(worker));
    assert!(fixture.run("down").await.status.success());
    wait_for(|| !alive(engine) && !alive(worker)).await;
    assert!(fixture.run("up").await.status.success());
    assert!(fixture.run("down").await.status.success());

    // Cook continues to own the API endpoint after a model is unloaded.
    assert!(TcpListener::bind(("127.0.0.1", fixture.port)).is_err());
    assert!(fixture.run("up").await.status.success());
    fixture.finish().await;
}

#[tokio::test]
async fn server_start_pull_load_and_shutdown_have_separate_lifecycles() {
    let fixture = Fixture::empty().await;
    let invalid_stop = fixture.command("stop").output().await.unwrap();
    assert_eq!(invalid_stop.status.code(), Some(2));
    assert!(String::from_utf8_lossy(&invalid_stop.stderr).contains("unexpected argument 'lfm3'"));
    // Starting Cook does not even parse a model recipe or require uv.
    let recipe = fixture.home.path().join("cookbooks/models/lfm3/lfm3.toml");
    fs::write(&recipe, "invalid recipe").unwrap();
    let started = fixture.server_command("start").output().await.unwrap();
    assert!(started.status.success());
    assert!(started.stdout.is_empty());
    assert_eq!(
        String::from_utf8(started.stderr.clone()).unwrap(),
        format!(
            "Cook is already running at http://127.0.0.1:{}\n",
            fixture.port
        )
    );
    assert!(!String::from_utf8_lossy(&started.stderr).contains("API key"));
    assert!(!fixture.home.path().join("api-key").exists());
    assert!(!fixture.home.path().join("runtimes").exists());
    assert!(!fixture.home.path().join("models").exists());
    assert!(!fixture.home.path().join("syncs").exists());
    assert!(!fixture.home.path().join("e0.sock").exists());
    fs::write(&recipe, include_str!("../cookbooks/models/lfm3/lfm3.toml")).unwrap();
    let client = reqwest::Client::builder().no_proxy().build().unwrap();
    let base = format!("http://127.0.0.1:{}", fixture.port);
    assert_eq!(
        client
            .get(format!("{base}/health"))
            .send()
            .await
            .unwrap()
            .status(),
        200
    );
    assert_eq!(
        client
            .get(format!("{base}/v1/models"))
            .send()
            .await
            .unwrap()
            .json::<serde_json::Value>()
            .await
            .unwrap(),
        serde_json::json!({"object":"list","data":[]})
    );
    assert_eq!(
        client
            .post(format!("{base}/v1/messages"))
            .send()
            .await
            .unwrap()
            .status(),
        503
    );

    Fixture::seed_snapshot(&fixture.cached_snapshot());
    let pulled = fixture.run("pull").await;
    assert!(
        pulled.status.success(),
        "{}",
        String::from_utf8_lossy(&pulled.stderr)
    );
    assert!(pulled.stdout.is_empty() && fixture.pull_notice(&pulled).is_empty());
    assert!(!fixture.home.path().join("runtimes").exists());
    assert!(!fixture.home.path().join("syncs").exists());
    assert!(!fixture.home.path().join("launches").exists());
    let snapshot = fixture.cached_snapshot();
    assert!(snapshot.join("model.safetensors").exists());
    assert!(snapshot.join("complete.json").exists());

    let listing = fixture.server_command("models").output().await.unwrap();
    assert!(listing.status.success());
    let table = String::from_utf8(listing.stdout).unwrap();
    assert_eq!(table.lines().count(), 2);
    assert!(!table.contains('\x1b'));
    for value in [
        "NAME",
        "VERSION",
        "PARAMS",
        "SIZE",
        "QUANT",
        "WEIGHTS",
        "CONTEXT",
        "ENGINE",
        "STATUS",
        "LAST USED",
        "lfm3",
        "1.7B",
        "4-bit",
        "huggingface",
        "8192",
        "vllm-metal",
        "stopped",
        "never",
    ] {
        assert!(table.contains(value), "{value}: {table}");
    }
    let catalog = client
        .get(format!("{base}/models"))
        .send()
        .await
        .unwrap()
        .json::<serde_json::Value>()
        .await
        .unwrap();
    assert_eq!(catalog[0]["name"], "lfm3");
    assert_eq!(catalog[0]["engine"], "vllm-metal");
    assert_eq!(catalog[0]["context_length"], 8192);
    assert_eq!(catalog[0]["display_name"], "LFM3-1.7B");
    assert_eq!(catalog[0]["parameter_size"], "1.7B");
    assert_eq!(catalog[0]["recipe_id"], "lfm3");
    let version = catalog[0]["recipe_version"].as_str().unwrap();
    let digest = version.strip_prefix("sha256:").unwrap();
    assert_eq!(digest.len(), 64);
    assert!(table.contains(&digest[..12]));
    assert!(!table.contains(digest));
    assert_eq!(catalog[0]["recipe_quantization"], "4bit");
    assert_eq!(catalog[0]["target"]["minimum-os"], "15.0");
    assert_eq!(catalog[0]["requirements"]["disk-bytes"], 991_059_565);
    assert_eq!(
        catalog[0]["requirements"]["minimum-ram-bytes"],
        1_509_954_298
    );
    assert_eq!(catalog[0]["requirements"]["weight-bytes"], 973_083_386);
    assert_eq!(catalog[0]["family"], "lfm");
    assert_eq!(catalog[0]["lab"], "Liquid AI");
    assert_eq!(catalog[0]["license"], "LFM Open License v1.0");
    assert_eq!(catalog[0]["release_date"], "2026-10-27");
    assert_eq!(catalog[0]["knowledge_cutoff"], serde_json::Value::Null);
    assert_eq!(
        catalog[0]["modalities"],
        serde_json::json!({"input":["text"],"output":["text"]})
    );
    assert_eq!(
        catalog[0]["capabilities"],
        serde_json::json!({"tools":false,"structured_output":null,"reasoning":true,"temperature":true,"top_p":true,"top_k":true})
    );
    assert_eq!(
        catalog[0]["limits"],
        serde_json::json!({"context":8192,"model_context":262144,"input":null,"output":null})
    );
    assert_eq!(
        catalog[0]["supported_apis"],
        serde_json::json!(["completions", "chat-completions", "responses", "messages"])
    );
    assert_eq!(
        catalog[0]["quantization"],
        serde_json::json!({"bits":4,"group_size":64,"method":"affine"})
    );
    assert!(catalog[0]["size_bytes"].as_u64().unwrap() > 0);
    assert!(catalog[0]["created"].as_u64().unwrap() > 0);
    assert!(catalog[0]["updated"].as_u64().unwrap() >= catalog[0]["created"].as_u64().unwrap());
    assert_eq!(catalog[0]["loaded"], false);
    assert_eq!(catalog[0]["status"], "stopped");
    assert!(catalog[0]["ready_at"].is_null());
    assert!(catalog[0]["last_used"].is_null());
    assert!(catalog[0].get("root").is_none());
    let standard_model = serde_json::json!({"id":"lfm3","object":"model","created":catalog[0]["created"],"owned_by":"LiquidAI","shutdown_date":null});
    let oai = client
        .get(format!("{base}/v1/models"))
        .send()
        .await
        .unwrap()
        .json::<serde_json::Value>()
        .await
        .unwrap();
    assert_eq!(
        oai,
        serde_json::json!({"object":"list","data":[standard_model.clone()]})
    );
    let model = client
        .get(format!("{base}/v1/models/lfm3"))
        .send()
        .await
        .unwrap()
        .json::<serde_json::Value>()
        .await
        .unwrap();
    assert_eq!(model, standard_model);
    assert_eq!(
        client
            .get(format!("{base}/v1/models/unknown"))
            .send()
            .await
            .unwrap()
            .status(),
        404
    );

    assert!(fixture.run("load").await.status.success());
    let engine = pid(&fixture.home.path().join("engine.pid"));
    let worker = pid(&fixture.home.path().join("worker.pid"));
    assert!(alive(engine) && alive(worker));
    let loaded = client
        .get(format!("{base}/models"))
        .send()
        .await
        .unwrap()
        .json::<serde_json::Value>()
        .await
        .unwrap();
    assert_eq!(loaded[0]["loaded"], true);
    assert_eq!(loaded[0]["status"], "idle");
    assert!(loaded[0]["ready_at"].is_number());
    assert!(loaded[0]["last_used"].is_number());
    assert_eq!(loaded[0]["updated"], catalog[0]["updated"]);
    let listing = fixture.server_command("models").output().await.unwrap();
    assert!(listing.status.success());
    let table = String::from_utf8(listing.stdout).unwrap();
    assert!(table.lines().next().unwrap().contains("UPTIME"));
    assert!(table.lines().nth(1).unwrap().contains("idle"));
    assert!(table.contains(&format!("{base}/v1")));
    let raw = client
        .get(format!("{base}/models"))
        .send()
        .await
        .unwrap()
        .bytes()
        .await
        .unwrap();
    let json = fixture
        .server_command("models")
        .arg("--json")
        .env("COLUMNS", "1")
        .output()
        .await
        .unwrap();
    assert!(
        json.status.success(),
        "{}",
        String::from_utf8_lossy(&json.stderr)
    );
    assert!(json.stderr.is_empty());
    assert_eq!(json.stdout, raw.as_ref());
    assert!(fixture.run("down").await.status.success());
    assert!(!alive(engine) && !alive(worker));
    assert!(snapshot.join("complete.json").exists());
    assert_eq!(
        client
            .get(format!("{base}/health"))
            .send()
            .await
            .unwrap()
            .status(),
        200
    );
    assert_eq!(
        client
            .get(format!("{base}/v1/models"))
            .send()
            .await
            .unwrap()
            .json::<serde_json::Value>()
            .await
            .unwrap(),
        serde_json::json!({"object":"list","data":[standard_model]})
    );
    assert!(TcpListener::bind(("127.0.0.1", fixture.port)).is_err());

    assert!(
        fixture
            .server_command("stop")
            .output()
            .await
            .unwrap()
            .status
            .success()
    );
    assert!(!fixture.home.path().join("control.sock").exists());
    assert!(TcpListener::bind(("127.0.0.1", fixture.port)).is_ok());
    let listing = fixture.server_command("models").output().await.unwrap();
    assert!(listing.status.success());
    assert!(
        String::from_utf8(listing.stdout)
            .unwrap()
            .lines()
            .nth(1)
            .unwrap()
            .contains("stopped")
    );
    let json = fixture
        .server_command("models")
        .arg("--json")
        .output()
        .await
        .unwrap();
    assert!(json.status.success());
    let mut expected = loaded;
    expected[0]["loaded"] = false.into();
    expected[0]["status"] = "stopped".into();
    expected[0]["ready_at"] = serde_json::Value::Null;
    expected[0]["running_version"] = serde_json::Value::Null;
    assert_eq!(
        serde_json::from_slice::<serde_json::Value>(&json.stdout).unwrap(),
        expected
    );
    fixture.finish().await;
}

#[tokio::test]
async fn routine_changes_are_silent_and_notices_use_stderr() {
    let mut fixture = Fixture::new().await;
    let quiet = |out: Output| {
        assert!(
            out.status.success() && out.stdout.is_empty() && out.stderr.is_empty(),
            "{out:?}"
        );
    };
    let first = fixture.run("pull").await;
    assert!(first.status.success() && first.stdout.is_empty());
    assert!(fixture.pull_notice(&first).is_empty());
    let cached = fixture.run("pull").await;
    assert!(cached.status.success() && cached.stdout.is_empty());
    assert_eq!(fixture.pull_notice(&cached), "lfm3 is already downloaded\n");
    let ready = fixture.run("up").await;
    assert!(ready.stderr.is_empty());
    assert_eq!(
        ready.stdout,
        format!("lfm3 is ready at http://127.0.0.1:{}/v1\n", fixture.port).as_bytes()
    );
    let reused = fixture
        .command("serve")
        .args(["--ttl", "1h"])
        .output()
        .await
        .unwrap();
    assert!(reused.status.success() && reused.stderr.is_empty());
    assert_eq!(
        reused.stdout,
        format!(
            "lfm3 is already running at http://127.0.0.1:{}/v1\n",
            fixture.port
        )
        .as_bytes()
    );
    quiet(fixture.run("down").await);
    let down = fixture.run("down").await;
    assert!(down.status.success() && down.stdout.is_empty());
    assert_eq!(down.stderr, b"lfm3 is already stopped\n");
    quiet(fixture.run("rm").await);
    quiet(fixture.server_command("stop").output().await.unwrap());
    assert!(fixture.controller.wait().await.unwrap().success());
    let stopped = fixture.server_command("stop").output().await.unwrap();
    assert!(stopped.status.success() && stopped.stdout.is_empty());
    assert_eq!(stopped.stderr, b"Cook is already stopped\n");
    let down = fixture.run("down").await;
    assert!(down.status.success() && down.stdout.is_empty());
    assert_eq!(down.stderr, b"lfm3 is already stopped\n");
    quiet(fixture.server_command("start").output().await.unwrap());
    quiet(
        fixture
            .server_command("start")
            .args(["--ttl", "1h"])
            .output()
            .await
            .unwrap(),
    );
    quiet(fixture.server_command("stop").output().await.unwrap());
}

#[tokio::test]
async fn model_name_suggestions_never_execute_the_suggested_command() {
    let mut fixture = Fixture::new().await;
    assert!(fixture.run("up").await.status.success());
    for action in ["pull", "up", "down", "remove", "rm"] {
        let out = fixture
            .server_command(action)
            .arg("lmf3")
            .output()
            .await
            .unwrap();
        assert_eq!(out.status.code(), Some(1));
        assert!(out.stdout.is_empty());
        let error = String::from_utf8_lossy(&out.stderr);
        if matches!(action, "pull" | "up") {
            assert!(error.contains("Unknown model"), "{error}");
        } else {
            assert!(error.contains("Did you mean \"lfm3\"?"), "{error}");
        }
    }
    assert!(alive(pid(&fixture.home.path().join("engine.pid"))));
    assert!(
        fixture
            .server_command("stop")
            .output()
            .await
            .unwrap()
            .status
            .success()
    );
    assert!(fixture.controller.wait().await.unwrap().success());
    let out = fixture.remove("lmf3").await;
    assert_eq!(
        out.stderr,
        b"model \"lmf3\" not found. Did you mean \"lfm3\"?\n"
    );
    assert!(
        fixture
            .cached_snapshot()
            .join("model.safetensors")
            .is_file()
    );
    assert!(!fixture.home.path().join("logs/lmf3.jsonl").exists());
}

#[tokio::test]
async fn interactive_progress_is_cleared_before_the_answer() {
    use std::io::Read;
    let fixture = Fixture::new().await;
    let (mut master, mut slave) = (-1, -1);
    assert_eq!(
        unsafe {
            libc::openpty(
                &mut master,
                &mut slave,
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                std::ptr::null_mut(),
            )
        },
        0
    );
    let mut terminal = unsafe { fs::File::from_raw_fd(master) };
    let tty = unsafe { fs::File::from_raw_fd(slave) };
    let mut child = fixture
        .command("up")
        .arg("test")
        .env("TERM", "xterm")
        .stdout(tty.try_clone().unwrap())
        .stderr(tty.try_clone().unwrap())
        .spawn()
        .unwrap();
    assert!(
        timeout(Duration::from_secs(10), child.wait())
            .await
            .unwrap()
            .unwrap()
            .success()
    );
    // Darwin discards pending output when the last slave descriptor closes.
    // Leave our slave open and drain what the completed process wrote.
    assert_eq!(
        unsafe { libc::fcntl(master, libc::F_SETFL, libc::O_NONBLOCK) },
        0
    );
    let mut bytes = Vec::new();
    if let Err(error) = terminal.read_to_end(&mut bytes) {
        assert_eq!(error.kind(), std::io::ErrorKind::WouldBlock);
    }
    let text = String::from_utf8(bytes).unwrap();
    assert!(text.contains("Starting vllm-metal..."), "{text:?}");
    assert!(
        text.trim_end().ends_with("\r\x1b[2Kreply: test"),
        "{text:?}"
    );
    assert!(!text.contains("is ready") && !text.contains("Logs:"));
    fixture.finish().await;
}

#[tokio::test]
async fn startup_reports_elapsed_time_and_only_current_engine_milestones() {
    use std::io::Write;
    use tokio::io::{AsyncBufReadExt, BufReader};

    let fixture = Fixture::new().await;
    let home = fixture.home.path();
    fs::write(home.join("lfm3.log"), "Application startup complete\n").unwrap();
    fs::write(home.join("not-ready"), "").unwrap();
    let mut stream = tokio::net::UnixStream::connect(home.join("control.sock"))
        .await
        .unwrap();
    stream.write_all(b"{\"model\":{\"model\":\"lfm3\",\"action\":{\"load\":{\"ttl\":null}},\"progress\":true}}\n").await.unwrap();
    let mut lines = BufReader::new(stream).lines();
    wait_for(|| home.join("engine.pid").exists()).await;
    let starting = fixture.catalog().await;
    assert_eq!(starting[0]["status"], "starting");
    assert_eq!(starting[0]["loaded"], false);
    assert!(starting[0]["ready_at"].is_null());
    let mut log = fs::OpenOptions::new()
        .append(true)
        .open(home.join("lfm3.log"))
        .unwrap();
    timeout(Duration::from_secs(12), async {
        let mut elapsed = 0;
        for (marker, expected) in [
            ("unrecognized output", "Starting vllm-metal..."),
            ("Resolved architecture: Lfm3ForCausalLM", "Loading lfm3..."),
            ("MLX-VLM model loaded in 0.09s", "Preparing KV cache..."),
            ("Warming up model...", "Warming up lfm3..."),
            ("Application startup complete", "Checking readiness..."),
        ] {
            writeln!(log, "INFO {marker} private-engine-detail").unwrap();
            loop {
                let line = lines.next_line().await.unwrap().unwrap();
                assert!(!line.contains("private-engine-detail"));
                let frame: serde_json::Value = serde_json::from_str(&line).unwrap();
                let progress = frame["progress"]
                    .as_str()
                    .expect("still waiting for health");
                let Some((label, seconds)) = progress.split_once("  ") else {
                    continue;
                };
                let seconds = seconds.strip_suffix('s').unwrap().parse::<u64>().unwrap();
                assert!(seconds >= elapsed && seconds > 0);
                elapsed = seconds;
                if label == expected {
                    break;
                }
            }
        }
        // Even a log message claiming success cannot replace the health probe.
        fs::remove_file(home.join("not-ready")).unwrap();
        loop {
            let line = lines.next_line().await.unwrap().unwrap();
            let frame: serde_json::Value = serde_json::from_str(&line).unwrap();
            if frame.get("progress").is_none() {
                assert_eq!(frame["ok"], true);
                assert!(frame["message"].as_str().unwrap().contains("lfm3 is ready"));
                break;
            }
        }
    })
    .await
    .expect("startup progress stalled");
    fixture.finish().await;
}

#[tokio::test]
async fn clients_waiting_on_one_worker_share_one_failure_record() {
    use tokio::io::{AsyncBufReadExt, BufReader};
    let fixture = Fixture::new().await;
    let home = fixture.home.path();
    fs::write(home.join("not-ready"), "").unwrap();
    let first = fixture
        .command("up")
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    wait_for(|| home.join("engine.pid").is_file()).await;
    // A second client seeing the loading phase confirms that both clients
    // are waiting on the same engine before we stop the fixture.
    let mut stream = tokio::net::UnixStream::connect(home.join("control.sock"))
        .await
        .unwrap();
    stream.write_all(b"{\"model\":{\"model\":\"lfm3\",\"action\":{\"load\":{\"ttl\":null}},\"progress\":true}}\n").await.unwrap();
    let mut lines = BufReader::new(stream).lines();
    let progress = timeout(Duration::from_secs(5), lines.next_line())
        .await
        .unwrap()
        .unwrap()
        .unwrap();
    assert!(progress.contains("Starting vllm-metal..."), "{progress}");
    unsafe {
        libc::kill(pid(&home.join("engine.pid")), libc::SIGTERM);
    }
    assert!(!first.wait_with_output().await.unwrap().status.success());
    let result = lines.next_line().await.unwrap().unwrap();
    assert!(result.contains("exited unexpectedly"), "{result}");
    let events = fs::read_to_string(home.join("logs/lfm3.jsonl")).unwrap();
    assert_eq!(events.lines().count(), 1);
    assert!(events.contains("engine_exited"));
    fixture.finish().await;
}

#[tokio::test]
async fn structured_errors_are_private_and_removed_alongside_raw_logs() {
    let fixture = Fixture::new().await;
    let home = fixture.home.path();
    let path = home.join("logs/lfm3.jsonl");
    fs::write(home.join("fail"), "").unwrap();
    let out = fixture
        .command("up")
        .arg("private prompt")
        .output()
        .await
        .unwrap();
    assert_eq!(out.status.code(), Some(1));
    assert!(out.stdout.is_empty());
    assert_eq!(
        String::from_utf8(out.stderr).unwrap(),
        format!(
            "failed to load \"lfm3\". The engine exited unexpectedly\nSee {}\n",
            path.display()
        )
    );
    assert_eq!(
        fs::metadata(&path).unwrap().permissions().mode() & 0o777,
        0o600
    );
    assert_eq!(
        fs::metadata(home.join("logs"))
            .unwrap()
            .permissions()
            .mode()
            & 0o777,
        0o700
    );
    fs::remove_file(home.join("fail")).unwrap();
    fs::write(
        home.join("completion-body"),
        r#"{"error":{"message":"private response"}}"#,
    )
    .unwrap();
    fs::write(home.join("completion-status"), "500").unwrap();
    let out = fixture
        .command("up")
        .arg("private prompt")
        .output()
        .await
        .unwrap();
    assert!(!out.status.success() && out.stdout.is_empty());
    let text = fs::read_to_string(&path).unwrap();
    for secret in [
        "private prompt",
        "private response",
        "download-only-test-token",
        "Bearer ",
        "authorization",
    ] {
        assert!(!text.contains(secret));
    }
    let events: Vec<serde_json::Value> = text
        .lines()
        .map(|line| serde_json::from_str(line).unwrap())
        .collect();
    assert_eq!(events.len(), 2);
    let first = &events[0];
    assert_eq!(first["level"], "error");
    assert_eq!(first["code"], "engine_exited");
    assert_eq!(first["command"], "up");
    assert_eq!(first["exit_code"], 42);
    assert_eq!(first["engine"], "vllm-metal");
    assert_eq!(first["model"], "lfm3");
    assert!(first["timestamp"].as_str().unwrap().ends_with('Z'));
    assert_eq!(events[1]["code"], "inference_failed");
    assert_eq!(events[1]["http_status"], 500);
    assert!(fixture.run("remove").await.status.success());
    assert!(!path.exists() && !home.join("lfm3.log").exists());
    fixture.finish().await;
}

#[tokio::test]
async fn unavailable_json_log_preserves_the_engine_failure_and_raw_log() {
    let fixture = Fixture::new().await;
    let home = fixture.home.path();
    fs::write(home.join("logs"), "occupied").unwrap();
    fs::write(home.join("fail"), "").unwrap();
    let output = fixture.run("up").await;
    assert_eq!(output.status.code(), Some(1));
    assert!(output.stdout.is_empty());
    let error = String::from_utf8(output.stderr).unwrap();
    assert!(error.contains("The engine exited unexpectedly"));
    assert!(error.contains(&home.join("lfm3.log").display().to_string()));
    assert_eq!(fs::read_to_string(home.join("logs")).unwrap(), "occupied");
    fixture.finish().await;
}

#[tokio::test]
async fn rotates_combined_output_while_the_engine_is_running() {
    let fixture = Fixture::new().await;
    assert!(fixture.run("up").await.status.success());
    let home = fixture.home.path();
    let engine = pid(&home.join("engine.pid"));
    let path = home.join("lfm3.log");
    fs::OpenOptions::new()
        .write(true)
        .open(&path)
        .unwrap()
        .set_len(10_000_000)
        .unwrap();
    reqwest::Client::builder()
        .no_proxy()
        .build()
        .unwrap()
        .post(format!("http://127.0.0.1:{}/v1/completions", fixture.port))
        .header("x-test-log", "1")
        .json(&serde_json::json!({"model": "lfm3"}))
        .send()
        .await
        .unwrap()
        .error_for_status()
        .unwrap();
    let expected = b"stdout\nstderr\n";
    wait_for(|| fs::metadata(&path).is_ok_and(|m| m.len() == expected.len() as u64)).await;
    assert_eq!(fs::read(&path).unwrap(), expected);
    assert_eq!(
        fs::metadata(home.join("lfm3.log.1")).unwrap().len(),
        10_000_000
    );
    assert!(alive(engine));
    fixture.finish().await;
}

#[tokio::test]
async fn controller_startup_errors_reach_the_terminal_and_controller_log() {
    let fixture = Fixture::new().await;
    let other = tempfile::tempdir_in("/tmp").unwrap();
    fs::write(
        other.path().join("controller.log"),
        "previous startup failed\n",
    )
    .unwrap();
    fs::create_dir(other.path().join("logs")).unwrap();
    for path in ["controller.log", "logs/controller.jsonl"] {
        fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(other.path().join(path))
            .unwrap()
            .set_len(9_999_999)
            .unwrap();
    }
    let output = fixture
        .server_command("start")
        .env("COOK_HOME", other.path())
        .output()
        .await
        .unwrap();
    assert_eq!(output.status.code(), Some(1));
    assert!(output.stdout.is_empty());
    assert_eq!(
        std::str::from_utf8(&output.stderr).unwrap(),
        format!(
            "port {} is in use. Set COOK_PORT to use a different port\n",
            fixture.port
        )
    );
    for path in ["controller.log.1", "logs/controller.jsonl.1"] {
        assert_eq!(
            fs::metadata(other.path().join(path)).unwrap().len(),
            9_999_999
        );
    }
    assert_eq!(
        fs::read(other.path().join("controller.log")).unwrap(),
        output.stderr
    );
    let entry: serde_json::Value = serde_json::from_str(
        &fs::read_to_string(other.path().join("logs/controller.jsonl")).unwrap(),
    )
    .unwrap();
    assert_eq!(entry["code"], "port_in_use");
    assert_eq!(entry["command"], "start");
    assert!(entry.get("model").is_none());
    fixture.finish().await;
}

#[tokio::test]
async fn remove_stops_only_the_named_model_and_keeps_shared_files_until_last_use() {
    let fixture = Fixture::new().await;
    let home = fixture.home.path();
    let snapshot = fixture.cached_snapshot();
    let recipe = home.join("cookbooks/models/lfm3/lfm3.toml");
    fs::copy(&recipe, home.join("cookbooks/models/shared/shared.toml")).unwrap();
    assert!(fixture.run("up").await.status.success());
    let engine = pid(&home.join("engine.pid"));
    let worker = pid(&home.join("worker.pid"));
    let runtime = fixture.runtime();
    assert!(
        fixture
            .server_command("pull")
            .arg("shared")
            .output()
            .await
            .unwrap()
            .status
            .success()
    );

    let metadata = snapshot.join(".huggingface/hub/metadata");
    assert!(metadata.is_file() && home.join("shared.log").is_file());
    fs::create_dir_all(home.join("logs")).unwrap();
    let archives = ["shared.log.1", "shared.log.3", "logs/shared.jsonl.2"];
    for archive in archives {
        fs::write(home.join(archive), "old").unwrap();
    }
    let removed = fixture.remove("shared").await;
    assert!(
        removed.status.success(),
        "{}",
        String::from_utf8_lossy(&removed.stderr)
    );
    assert!(removed.stdout.is_empty());
    assert_eq!(
        removed.stderr,
        b"Removed shared. Kept model files shared with other models\n"
    );
    assert!(alive(engine));
    assert!(metadata.is_file() && home.join("lfm3.log").is_file());
    for archive in archives {
        assert!(!home.join(archive).exists());
    }
    assert!(!home.join("shared.log").exists());
    assert!(snapshot.join("model.safetensors").exists());
    assert!(runtime.is_dir());
    let base = format!("http://127.0.0.1:{}", fixture.port);
    let client = reqwest::Client::builder().no_proxy().build().unwrap();
    assert_eq!(
        client
            .get(format!("{base}/v1/models/shared"))
            .send()
            .await
            .unwrap()
            .status(),
        404
    );
    let models: Vec<serde_json::Value> = client
        .get(format!("{base}/models"))
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(models.len(), 1);
    assert_eq!(models[0]["name"], "lfm3");
    assert_eq!(models[0]["loaded"], true);

    assert!(fixture.remove("lfm3").await.status.success());
    assert!(!alive(engine) && !alive(worker));
    assert!(!home.join("e0.sock").exists());
    assert!(!metadata.exists() && !home.join("lfm3.log").exists());
    assert!(!home.join("external-hf").exists());
    assert_eq!(
        client
            .post(format!("{base}/v1/chat/completions"))
            .send()
            .await
            .unwrap()
            .status(),
        503
    );
    assert!(!snapshot.exists());
    assert!(!home.join("models/LiquidAI").exists());
    assert!(recipe.is_file() && !runtime.exists());
    assert!(home.join("models/test/another-checkpoint").is_dir());
    assert_eq!(fs::read_to_string(home.join("models.json")).unwrap(), "[]");
    let absent = fixture.remove("lfm3").await;
    assert!(!absent.status.success());
    assert_eq!(
        absent.stderr,
        b"model \"lfm3\" not found. Run 'cook models' to list local models\n"
    );
    Fixture::seed_snapshot(&snapshot);
    assert!(fixture.run("pull").await.status.success());
    assert!(snapshot.join("model.safetensors").is_file());
    fixture.finish().await;
}

#[tokio::test]
async fn rm_leaves_the_same_revision_in_the_external_hub_untouched() {
    let fixture = Fixture::new().await;
    let home = fixture.home.path();
    let snapshot = fixture.cached_snapshot();
    let hub = home
        .join("external-hf/hub/models--LiquidAI--LFM3-1.7B-MLX-4bit/snapshots")
        .join(snapshot.file_name().unwrap());
    fs::create_dir_all(&hub).unwrap();
    let weights = hub.join("model.safetensors");
    fs::write(&weights, "another app's weights").unwrap();
    fs::write(hub.join("config.json"), "unrelated metadata").unwrap();
    assert!(fixture.run("up").await.status.success());
    assert!(snapshot.join(".huggingface/hub/metadata").is_file());
    assert!(fixture.run("rm").await.status.success());
    assert!(!snapshot.exists() && !home.join("lfm3.log").exists());
    assert_eq!(
        fs::read_to_string(&weights).unwrap(),
        "another app's weights"
    );
    assert_eq!(
        fs::read_to_string(hub.join("config.json")).unwrap(),
        "unrelated metadata"
    );
    fixture.finish().await;
}

#[tokio::test]
async fn removal_rejects_a_redirected_hf_directory_and_preserves_the_catalog() {
    use std::os::unix::fs::symlink;
    let fixture = Fixture::new().await;
    let home = fixture.home.path();
    assert!(fixture.run("pull").await.status.success());
    let snapshot = fixture.cached_snapshot();
    let outside = home.join("external-hf");
    fs::create_dir(&outside).unwrap();
    fs::write(outside.join("keep"), "other app").unwrap();
    let hf_home = snapshot.join(".huggingface");
    symlink(&outside, &hf_home).unwrap();
    assert!(!fixture.run("up").await.status.success());
    assert!(!fixture.run("rm").await.status.success());
    assert!(snapshot.exists() && home.join("lfm3.log").exists());
    fs::remove_file(&hf_home).unwrap();
    // A redirected child must also be rejected on launch. Removing the
    // private directory only unlinks the child and leaves its target alone.
    fs::create_dir(&hf_home).unwrap();
    symlink(&outside, hf_home.join("hub")).unwrap();
    assert!(!fixture.run("up").await.status.success());
    assert!(fixture.run("rm").await.status.success());
    assert!(!outside.join("metadata").exists());
    assert_eq!(
        fs::read_to_string(outside.join("keep")).unwrap(),
        "other app"
    );
    fixture.finish().await;
}

#[tokio::test]
async fn remove_cancels_an_initial_load_before_registration() {
    let fixture = Fixture::empty().await;
    let home = fixture.home.path();
    fs::write(home.join("block-setup"), "").unwrap();
    let starting = fixture
        .command("up")
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    wait_for(|| home.join("setup.pid").exists()).await;
    let setup = pid(&home.join("setup.pid"));
    let removed = fixture.remove("lfm3").await;
    assert!(
        removed.status.success(),
        "{}",
        String::from_utf8_lossy(&removed.stderr)
    );
    assert!(!alive(setup));
    assert!(!starting.wait_with_output().await.unwrap().status.success());
    assert!(!fixture.cached_snapshot().exists());
    assert!(!home.join("lfm3.log").exists());
    assert!(home.join("control.sock").exists());
    assert!(!fixture.remove("lfm3").await.status.success());
    fixture.finish().await;
}

#[tokio::test]
async fn pull_clients_share_progress_and_finish_after_the_first_client_leaves() {
    let fixture = Fixture::new().await;
    let lock = fixture.block_download();
    let first = fixture.watch_pull().await;
    let mut second = fixture.watch_pull().await;
    drop(first);
    let mut late = fixture.watch_pull().await;
    drop(lock);

    for client in [&mut second, &mut late] {
        let reply = timeout(Duration::from_secs(5), client.next_line())
            .await
            .unwrap()
            .unwrap()
            .unwrap();
        assert_eq!(reply, r#"{"ok":true,"message":""}"#);
    }
    let log = fs::read_to_string(fixture.home.path().join("lfm3.log")).unwrap();
    assert_eq!(log.matches("Preparing model").count(), 1);
    assert!(!log.contains("Using cached model snapshot"));
    assert!(!fixture.home.path().join("logs/controller.jsonl").exists());
    fixture.finish().await;
}

#[tokio::test]
async fn last_disconnected_puller_cancels_even_without_progress_updates() {
    let fixture = Fixture::new().await;
    fixture.add_small_recipe();
    let lock = fixture.block_download();
    let quiet = fixture
        .command("pull")
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    // The worker tightens the lock's permissions before waiting for it.
    wait_for(|| lock.metadata().unwrap().permissions().mode() & 0o777 == 0o600).await;
    let mut other = fixture.watch_pull().await;
    assert_eq!(
        unsafe { libc::kill(quiet.id().unwrap() as i32, libc::SIGINT) },
        0
    );
    let out = timeout(Duration::from_secs(5), quiet.wait_with_output())
        .await
        .unwrap()
        .unwrap();
    assert_eq!(out.status.code(), Some(130));
    assert!(out.stdout.is_empty() && fixture.pull_notice(&out).is_empty());

    // The second client still owns the download. A different model must wait.
    let busy = fixture
        .server_command("pull")
        .arg("small")
        .output()
        .await
        .unwrap();
    assert!(!busy.status.success());
    assert!(String::from_utf8_lossy(&busy.stderr).contains("already pulling"));

    // EOF must release the last subscription even while the worker is blocked.
    other.get_mut().get_mut().shutdown().await.unwrap();
    assert!(
        timeout(Duration::from_secs(5), other.next_line())
            .await
            .unwrap()
            .unwrap()
            .is_none()
    );
    let next = fixture
        .server_command("pull")
        .arg("small")
        .output()
        .await
        .unwrap();
    assert!(
        next.status.success(),
        "{}",
        String::from_utf8_lossy(&next.stderr)
    );
    drop(lock);
    assert!(!fixture.cached_snapshot().join("complete.json").exists());
    assert!(!fixture.home.path().join("logs/lfm3.jsonl").exists());
    assert!(!fixture.home.path().join("logs/controller.jsonl").exists());
    assert!(fixture.run("pull").await.status.success());
    fixture.finish().await;
}

#[tokio::test]
async fn remove_cancels_a_pending_pull_and_preserves_the_other_models_snapshot() {
    let fixture = Fixture::new().await;
    let home = fixture.home.path();
    fs::copy(
        home.join("cookbooks/models/lfm3/lfm3.toml"),
        home.join("cookbooks/models/shared/shared.toml"),
    )
    .unwrap();
    assert!(fixture.run("pull").await.status.success());

    // Hold the snapshot lock. Cook tightens permissions when it opens the
    // lock file, so we know the second pull is waiting before removing it.
    let snapshot = fixture.cached_snapshot();
    let lock = fixture.block_download();
    let pulling = fixture
        .server_command("pull")
        .arg("shared")
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    wait_for(|| lock.metadata().unwrap().permissions().mode() & 0o777 == 0o600).await;
    let removed = fixture.remove("shared").await;
    assert!(
        removed.status.success(),
        "{}",
        String::from_utf8_lossy(&removed.stderr)
    );
    drop(lock);
    assert!(!pulling.wait_with_output().await.unwrap().status.success());
    assert!(snapshot.join("model.safetensors").is_file());
    assert!(fixture.remove("lfm3").await.status.success());
    assert!(!snapshot.exists());
    fixture.finish().await;
}

#[tokio::test]
async fn offline_removal_checks_the_saved_runtime_key_for_each_model() {
    let mut fixture = Fixture::new().await;
    assert!(fixture.up("lfm3").await.status.success());
    let runtime = fixture.runtime();
    fixture.alias("shared");
    assert!(
        fixture
            .server_command("pull")
            .arg("shared")
            .output()
            .await
            .unwrap()
            .status
            .success()
    );
    assert!(
        fixture
            .server_command("stop")
            .output()
            .await
            .unwrap()
            .status
            .success()
    );
    assert!(fixture.controller.wait().await.unwrap().success());
    assert!(fixture.remove("lfm3").await.status.success());
    assert!(runtime.is_dir());
    assert!(fixture.remove("shared").await.status.success());
    assert!(!runtime.exists());
    assert!(!fixture.home.path().join("control.sock").exists());
}

#[tokio::test]
async fn rm_uses_the_saved_revision_without_starting_cook() {
    let mut fixture = Fixture::new().await;
    let home = fixture.home.path();
    assert!(fixture.run("pull").await.status.success());
    assert!(
        fixture
            .server_command("stop")
            .output()
            .await
            .unwrap()
            .status
            .success()
    );
    let exit = fixture.controller.wait().await.unwrap();
    assert!(
        exit.success(),
        "Controller exited with {exit}: {}",
        fs::read_to_string(home.join("controller.log")).unwrap()
    );
    let snapshot = fixture.cached_snapshot();
    fs::write(
        home.join("cookbooks/models/lfm3/lfm3.toml"),
        "broken recipe",
    )
    .unwrap();
    let lock = fs::File::open(home.join("controller.lock")).unwrap();
    fs2::FileExt::try_lock_exclusive(&lock).unwrap();
    assert!(!fixture.remove("lfm3").await.status.success());
    drop(lock);
    for (verb, args) in [
        ("remove", vec![]),
        ("rm", vec![]),
        ("remove", vec!["../lfm3"]),
        ("rm", vec!["../lfm3"]),
        ("rm", vec!["lfm3", "--purge"]),
        ("models", vec!["remove", "lfm3"]),
        ("models", vec!["--json", "remove", "lfm3"]),
    ] {
        let error = fixture
            .server_command(verb)
            .args(args)
            .output()
            .await
            .unwrap();
        assert_eq!(error.status.code(), Some(2));
    }
    assert!(snapshot.join("complete.json").is_file());
    let removed = fixture.run("rm").await;
    assert!(
        removed.status.success(),
        "{}",
        String::from_utf8_lossy(&removed.stderr)
    );
    assert!(!snapshot.exists());
    assert!(!home.join("lfm3.log").exists());
    assert!(!home.join("control.sock").exists());
    assert!(!home.join("runtimes").exists());
    let models = fixture
        .server_command("models")
        .arg("--json")
        .output()
        .await
        .unwrap();
    assert_eq!(models.stdout, b"[]");
}

#[tokio::test]
async fn catalog_probes_are_quiet_but_incomplete_control_requests_are_logged() {
    let fixture = Fixture::empty().await;
    let home = fixture.home.path();
    for _ in 0..4 {
        assert!(fixture.catalog().await.is_empty());
    }

    // Unlike a catalog probe, a client that starts a frame must finish it.
    let mut stream = tokio::net::UnixStream::connect(home.join("control.sock"))
        .await
        .unwrap();
    stream.write_all(b"{").await.unwrap();
    stream.shutdown().await.unwrap();
    let log = || fs::read_to_string(home.join("controller.log")).unwrap();
    wait_for(|| log().contains("Incomplete or oversized control request")).await;
    let raw = log();
    assert_eq!(raw.matches("Control request:").count(), 1, "{raw}");
    let events = fs::read_to_string(home.join("logs/controller.jsonl")).unwrap();
    let event: serde_json::Value = serde_json::from_str(&events).unwrap();
    assert_eq!(event["code"], "control_request_failed");
    fixture.finish().await;
}

#[tokio::test]
async fn model_listing_is_read_only_preserves_order_and_never_starts_a_server() {
    let home = tempfile::Builder::new()
        .prefix("cook-list-test-")
        .tempdir_in("/tmp")
        .unwrap();
    let command = || {
        let mut command = Command::new(env!("CARGO_BIN_EXE_cook"));
        command
            .arg("models")
            .env_remove("COLUMNS")
            .env("COOK_HOME", home.path())
            .env("COOK_PORT", "3500");
        command
    };
    let empty = command().arg("--json").output().await.unwrap();
    assert!(empty.status.success());
    assert_eq!(empty.stdout, b"[]");
    assert!(empty.stderr.is_empty());
    let listing = command().output().await.unwrap();
    assert!(listing.status.success());
    assert_eq!(
        listing.stdout,
        b"No local models. Run 'cook pull lfm3' to download one\n"
    );
    let catalog = serde_json::json!([
        {"name":"recent","recipe_version":format!("sha256:{}", "0123456789abcdef".repeat(4)),"parameter_size":"1.7B","size_bytes":991059565,"context_length":8192,"quantization":{"bits":4},"engine":"vllm-metal"},
        {"name":"older"}
    ]).to_string();
    fs::write(home.path().join("models.json"), &catalog).unwrap();
    let listing = command().output().await.unwrap();
    assert!(listing.status.success());
    let table = String::from_utf8(listing.stdout).unwrap();
    let rows: Vec<_> = table.lines().collect();
    assert_eq!(rows.len(), 3);
    assert_eq!(
        rows[1].split_whitespace().collect::<Vec<_>>(),
        [
            "recent",
            "0123456789ab",
            "1.7B",
            "991.1",
            "MB",
            "4-bit",
            "-",
            "8192",
            "vllm-metal",
            "stopped",
            "never"
        ]
    );
    assert_eq!(
        rows[2].split_whitespace().collect::<Vec<_>>(),
        [
            "older", "-", "-", "-", "-", "-", "-", "-", "stopped", "never"
        ]
    );
    let narrow = command().env("COLUMNS", "24").output().await.unwrap();
    assert!(narrow.status.success());
    let narrow = String::from_utf8(narrow.stdout).unwrap();
    assert!(narrow.lines().all(|line| line.len() <= 24));
    assert!(narrow.lines().next().unwrap().contains("STATUS"));
    assert!(!narrow.lines().next().unwrap().contains("ENGINE"));
    assert!(narrow.lines().nth(1).unwrap().starts_with("recent"));
    assert!(narrow.lines().nth(2).unwrap().starts_with("older"));
    let output = command().arg("--json").output().await.unwrap();
    assert!(output.status.success());
    assert!(output.stderr.is_empty());
    let models: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(models[0]["name"], "recent");
    assert_eq!(models[0]["parameter_size"], "1.7B");
    assert!(models[1]["parameter_size"].is_null());
    assert_eq!(models[1]["name"], "older");
    assert_eq!(models[0]["loaded"], false);
    assert_eq!(models[1]["size_bytes"], serde_json::Value::Null);
    assert_eq!(
        fs::read_to_string(home.path().join("models.json")).unwrap(),
        catalog
    );
    for file in ["control.sock", "api-key", "models", "runtimes"] {
        assert!(!home.path().join(file).exists(), "listing created {file}");
    }
}

#[tokio::test]
async fn each_download_uses_the_calling_shells_current_hugging_face_login() {
    use tokio::io::{AsyncBufReadExt, BufReader};

    let home = tempfile::Builder::new()
        .permissions(fs::Permissions::from_mode(0o700))
        .tempdir_in("/tmp")
        .unwrap();
    let registry = catalog::start(home.path()).unwrap();
    let token = home.path().join("active-token");
    let listener = tokio::net::UnixListener::bind(home.path().join("control.sock")).unwrap();
    // One controller stays up while multiple shells log in, switch, and log out.
    for (verb, saved, explicit, expected) in [
        ("pull", Some("first"), None, Some("first")),
        ("up", Some("second"), None, Some("second")),
        ("pull", Some("second"), Some("shell"), Some("shell")),
        ("up", Some("second"), Some("rotated"), Some("rotated")),
        ("pull", None, None, None),
        ("down", Some("third"), Some("shell"), None),
        ("start", Some("third"), Some("shell"), None),
    ] {
        if let Some(value) = saved {
            fs::write(&token, format!("{value}\n")).unwrap();
        } else {
            fs::remove_file(&token).unwrap();
        }
        let mut client = Command::new(env!("CARGO_BIN_EXE_cook"));
        client
            .arg(verb)
            .env("COOK_HOME", home.path())
            .env("HF_TOKEN_PATH", &token)
            .env_remove("HF_TOKEN")
            .env_remove("HUGGING_FACE_HUB_TOKEN")
            .env_remove("HF_HUB_DISABLE_IMPLICIT_TOKEN");
        if verb != "start" {
            client.arg("lfm3");
        }
        if matches!(verb, "pull" | "up") {
            client.args(["--url", &registry, "--insecure"]);
        }
        if let Some(value) = explicit {
            client.env("HF_TOKEN", value);
        }
        let serve = async {
            let (mut stream, _) = listener.accept().await.unwrap();
            let mut line = String::new();
            BufReader::new(&mut stream)
                .read_line(&mut line)
                .await
                .unwrap();
            let request: serde_json::Value = serde_json::from_str(&line).unwrap();
            assert_eq!(request["model"]["hf_token"].as_str(), expected);
            if expected.is_none() {
                assert!(!line.contains("hf_token"));
            }
            stream
                .write_all(b"{\"ok\":true,\"message\":\"ready\"}\n")
                .await
                .unwrap();
        };
        let (result, ()) = timeout(Duration::from_secs(5), async {
            tokio::join!(client.output(), serve)
        })
        .await
        .unwrap();
        assert!(result.unwrap().status.success());
    }
}

#[tokio::test]
async fn controller_accepts_long_tokens_without_persisting_them_or_passing_them_to_engines() {
    let fixture = Fixture::new().await;
    let token = "test-login-".repeat(200);
    for verb in ["pull", "up"] {
        let output = fixture
            .command(verb)
            .env("HF_TOKEN", &token)
            .output()
            .await
            .unwrap();
        assert!(output.status.success(), "{output:?}");
        for data in [&output.stdout, &output.stderr] {
            assert!(!String::from_utf8_lossy(data).contains("test-login-"));
        }
    }
    for file in [
        "controller.log",
        "lfm3.log",
        "models.json",
        "engine-args.json",
        "observed-env.json",
    ] {
        let data = fs::read_to_string(fixture.home.path().join(file)).unwrap();
        assert!(!data.contains("test-login-"), "{file}");
    }
    fixture.finish().await;
}

#[tokio::test]
async fn clients_reuse_the_legacy_control_protocol_and_explain_when_ttl_needs_a_restart() {
    use tokio::io::{AsyncBufReadExt, BufReader};

    let home = tempfile::Builder::new()
        .prefix("cook-legacy-test-")
        .permissions(fs::Permissions::from_mode(0o700))
        .tempdir_in("/tmp")
        .unwrap();
    let listener = tokio::net::UnixListener::bind(home.path().join("control.sock")).unwrap();
    let legacy = tokio::spawn(async move {
        loop {
            let (mut stream, _) = listener.accept().await.unwrap();
            let mut line = String::new();
            BufReader::new(&mut stream)
                .read_line(&mut line)
                .await
                .unwrap();
            let request: serde_json::Value = serde_json::from_str(&line).unwrap();
            let response = if matches!(
                request.as_str(),
                Some("ping" | "run" | "pull" | "stopmodel")
            ) {
                serde_json::json!({"ok":true,"message":"Cook is ready"})
            } else {
                let variant = request.as_object().unwrap().keys().next().unwrap();
                serde_json::json!({"ok":false,"message":format!("Invalid control request: unknown variant `{variant}`, expected one of `ping`, `pull`, `run`, `stopmodel`, `shutdown`")})
            };
            stream
                .write_all(format!("{response}\n").as_bytes())
                .await
                .unwrap();
        }
    });
    // Versioned requests must never be retried as an unversioned legacy load.
    let registry = catalog::start(home.path()).unwrap();
    for args in [
        vec!["start"],
        vec!["pull", "lfm3"],
        vec!["load", "lfm3"],
        vec!["serve", "lfm3"],
        vec!["up", "lfm3", "hi"],
        vec!["down", "lfm3"],
        vec!["down", "small"],
        vec!["start", "--ttl", "1m"],
        vec!["load", "lfm3", "--ttl", "1m"],
    ] {
        let mut command = Command::new(env!("CARGO_BIN_EXE_cook"));
        command.args(&args);
        let named = matches!(args[0], "pull" | "load" | "serve" | "up");
        if named {
            command.args(["--url", &registry, "--insecure"]);
        }
        let output = timeout(
            Duration::from_secs(10),
            command
                .env("COOK_HOME", home.path())
                .kill_on_drop(true)
                .output(),
        )
        .await
        .unwrap()
        .unwrap();
        let error = String::from_utf8_lossy(&output.stderr);
        if args.contains(&"small") {
            assert!(!output.status.success());
            assert!(error.contains("only supports LFM3"), "{error}");
        } else if args.contains(&"--ttl") {
            assert!(!output.status.success());
            assert!(error.contains("does not support --ttl"), "{error}");
            assert!(error.contains("cook stop"), "{error}");
        } else if named {
            assert!(!output.status.success());
            assert!(error.contains("invalid control request"), "{error}");
        } else {
            assert!(output.status.success(), "{args:?}: {error}");
        }
    }
    legacy.abort();
}

#[tokio::test]
async fn concurrent_bare_start_launches_one_server_without_recipes_or_uv() {
    let home = tempfile::Builder::new()
        .prefix("cook-start-test-")
        .permissions(fs::Permissions::from_mode(0o700))
        .tempdir_in("/tmp")
        .unwrap();
    let port = TcpListener::bind("127.0.0.1:0")
        .unwrap()
        .local_addr()
        .unwrap()
        .port();
    let command = |verb: &str| {
        let mut command = Command::new(env!("CARGO_BIN_EXE_cook"));
        command
            .arg(verb)
            .env("COOK_HOME", home.path())
            .env("COOK_PORT", port.to_string())
            .env("PATH", "/usr/bin:/bin")
            .kill_on_drop(true);
        command
    };
    // An old key file should neither block startup nor get overwritten.
    let legacy = home.path().join("api-key");
    fs::write(&legacy, "obsolete").unwrap();
    let (first, second) = tokio::join!(command("start").output(), command("start").output());
    let first = first.unwrap();
    let second = second.unwrap();
    let empty = !home.path().join("models").exists() && !home.path().join("runtimes").exists();
    // Always clean up the detached server before asserting either client's result.
    let stopped = timeout(Duration::from_secs(20), command("stop").output())
        .await
        .unwrap()
        .unwrap();
    assert!(
        first.status.success(),
        "{}",
        String::from_utf8_lossy(&first.stderr)
    );
    assert!(
        second.status.success(),
        "{}",
        String::from_utf8_lossy(&second.stderr)
    );
    assert!(empty);
    assert_eq!(fs::read_to_string(legacy).unwrap(), "obsolete");
    assert!(stopped.status.success());
    assert!(!home.path().join("control.sock").exists());
}

#[tokio::test]
async fn failed_start_can_retry_and_down_cancels_pending_readiness() {
    let fixture = Fixture::new().await;
    fs::write(fixture.home.path().join("fail"), "").unwrap();
    let failed = fixture.run("load").await;
    assert!(!failed.status.success());
    assert!(String::from_utf8_lossy(&failed.stderr).contains("The engine exited unexpectedly"));
    fs::remove_file(fixture.home.path().join("fail")).unwrap();
    fs::write(fixture.home.path().join("not-ready"), "").unwrap();
    let mut starting = fixture
        .command("load")
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    wait_for(|| fixture.home.path().join("engine.pid").exists()).await;
    sleep(Duration::from_millis(500)).await;
    assert!(starting.try_wait().unwrap().is_none());
    assert!(fixture.run("down").await.status.success());
    let cancelled = timeout(Duration::from_secs(10), starting.wait_with_output())
        .await
        .unwrap()
        .unwrap();
    assert!(!cancelled.status.success());
    fs::remove_file(fixture.home.path().join("not-ready")).unwrap();
    assert!(fixture.run("load").await.status.success());
    let engine = pid(&fixture.home.path().join("engine.pid"));
    let worker = pid(&fixture.home.path().join("worker.pid"));
    // Controller termination must also clean up a running engine and worker.
    unsafe {
        libc::kill(fixture.controller.id().unwrap() as i32, libc::SIGTERM);
    }
    wait_for(|| !alive(engine) && !alive(worker)).await;
    fixture.finish().await;
}

#[tokio::test]
async fn runtime_setup_retries_caches_success_and_can_be_cancelled() {
    let fixture = Fixture::new().await;
    fs::write(fixture.home.path().join("fail-setup"), "").unwrap();
    assert!(!fixture.run("load").await.status.success());
    let runtime = fixture.runtime();
    assert!(!runtime.join("uv.lock").exists());
    fs::remove_file(fixture.home.path().join("fail-setup")).unwrap();
    assert!(fixture.run("load").await.status.success());
    let lock = fs::read(runtime.join("uv.lock")).unwrap();
    assert!(fixture.run("down").await.status.success());
    assert!(fixture.run("load").await.status.success());
    assert!(fixture.run("down").await.status.success());
    // uv audits every start while reusing the lock resolved on this machine.
    assert_eq!(
        fs::read_to_string(fixture.home.path().join("syncs")).unwrap(),
        "sync\nsync\nsync\n"
    );
    assert_eq!(fs::read(runtime.join("uv.lock")).unwrap(), lock);
    assert_eq!(
        fs::read_to_string(fixture.home.path().join("resolves")).unwrap(),
        "resolve\n"
    );

    fs::remove_file(runtime.join(".venv/bin/python")).unwrap();
    assert!(fixture.run("load").await.status.success());
    assert!(fixture.run("down").await.status.success());
    assert!(runtime.join(".venv/bin/python").exists());

    fs::write(fixture.home.path().join("block-setup"), "").unwrap();
    let starting = fixture
        .command("load")
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .unwrap();
    wait_for(|| fixture.home.path().join("setup.pid").exists()).await;
    let setup_pid = pid(&fixture.home.path().join("setup.pid"));
    assert!(fixture.run("down").await.status.success());
    assert!(!starting.wait_with_output().await.unwrap().status.success());
    assert!(!alive(setup_pid));
    assert_eq!(fs::read(runtime.join("uv.lock")).unwrap(), lock);
    fs::remove_file(fixture.home.path().join("block-setup")).unwrap();
    assert!(fixture.run("load").await.status.success());
    fixture.finish().await;
}

#[tokio::test]
async fn parent_defaults_and_child_overrides_keep_the_reviewed_engine() {
    let fixture = Fixture::new().await;
    let parent_path = fixture
        .home
        .path()
        .join("cookbooks/engines/vllm-metal.toml");
    let recipe_path = fixture.home.path().join("cookbooks/models/lfm3/lfm3.toml");
    let mut parent: toml::Value =
        toml::from_str(include_str!("../cookbooks/engines/vllm-metal.toml")).unwrap();
    let defaults = toml::toml! {
        max-model-len = 6144
        gpu-memory-utilization = 0.25
        max-num-seqs = 4
        dtype = "bfloat16"
    };
    parent["tool"]["cook"]
        .as_table_mut()
        .unwrap()
        .insert("server".into(), defaults.into());
    fs::write(&parent_path, toml::to_string(&parent).unwrap()).unwrap();
    let mut recipe: toml::Value =
        toml::from_str(&fs::read_to_string(&recipe_path).unwrap()).unwrap();
    // Exercise the optional, explicit nightly index independently of the bundled pins.
    recipe["runtime"] = parent["tool"]["cook"]["runtime"].clone();
    recipe["runtime"]["pytorch"]["index"] = "nightly-cpu".into();
    recipe["server"]
        .as_table_mut()
        .unwrap()
        .insert("max-model-len".into(), 4096.into());
    recipe["server"]
        .as_table_mut()
        .unwrap()
        .remove("gpu-memory-utilization");
    fs::write(&recipe_path, toml::to_string(&recipe).unwrap()).unwrap();
    assert!(fixture.run("load").await.status.success());
    let original_runtime = fixture.runtime();
    let args: Vec<String> = serde_json::from_str(
        &fs::read_to_string(fixture.home.path().join("engine-args.json")).unwrap(),
    )
    .unwrap();
    assert!(args.starts_with(&["-I".into(), "-m".into(), "vllm.entrypoints.cli.main".into()]));
    let option = |name: &str| args[args.iter().position(|arg| arg == name).unwrap() + 1].clone();
    assert_eq!(option("--max-model-len"), "4096");
    assert_eq!(option("--max-num-seqs"), "4");
    assert_eq!(option("--dtype"), "bfloat16");
    assert_eq!(option("--gpu-memory-utilization"), "0.25");
    assert_eq!(option("--reasoning-parser"), "qwen3");
    assert!(!args.contains(&"--default-chat-template-kwargs".into()));
    assert_eq!(option("--load-format"), "safetensors");
    assert!(args.contains(&"--no-trust-remote-code".into()));
    assert!(args.contains(&"--language-model-only".into()));
    assert!(!args.contains(&"--trust-remote-code".into()));
    let project: toml::Value =
        toml::from_str(&fs::read_to_string(original_runtime.join("pyproject.toml")).unwrap())
            .unwrap();
    assert!(project["tool"].get("cook").is_none());
    assert!(parent["project"].get("dependencies").is_none());
    assert!(parent["project"].get("requires-python").is_none());
    let dependencies = project["project"]["dependencies"].as_array().unwrap();
    assert!(dependencies[0].as_str().unwrap().contains("/v0.34.0/"));
    assert!(
        dependencies[0]
            .as_str()
            .unwrap()
            .ends_with(recipe["runtime"]["vllm"]["sha256"].as_str().unwrap())
    );
    assert_eq!(
        project["tool"]["uv"]["index"][0]["explicit"].as_bool(),
        Some(true)
    );
    let observed: serde_json::Value = serde_json::from_str(
        &fs::read_to_string(fixture.home.path().join("observed-env.json")).unwrap(),
    )
    .unwrap();
    assert_eq!(observed["PYTHONPATH"], serde_json::Value::Null);
    assert_eq!(observed["HF_ENDPOINT"], serde_json::Value::Null);
    assert_eq!(observed["UV_INDEX"], serde_json::Value::Null);
    assert_eq!(observed["VLLM_PLUGINS"], "metal,metal_model_metadata");
    assert_eq!(observed["VLLM_METAL_BACKEND"], "mlx");
    assert!(fixture.run("down").await.status.success());

    recipe["model"]["id"] = "test/another-checkpoint".into();
    recipe["model"]["revision"] = "b".repeat(40).into();
    let server = recipe["server"].as_table_mut().unwrap();
    server.insert("dtype".into(), "float16".into());
    server.insert("max-num-seqs".into(), 2.into());
    fs::write(&recipe_path, toml::to_string(&recipe).unwrap()).unwrap();
    assert!(fixture.run("load").await.status.success());
    assert_eq!(fixture.runtime(), original_runtime);
    let args: Vec<String> = serde_json::from_str(
        &fs::read_to_string(fixture.home.path().join("engine-args.json")).unwrap(),
    )
    .unwrap();
    let snapshot = fixture
        .home
        .path()
        .join("models/test/another-checkpoint")
        .join("b".repeat(40));
    assert!(args.contains(&snapshot.to_string_lossy().into_owned()));
    assert!(!args.contains(&"--revision".into()));
    assert!(args.windows(2).any(|pair| pair == ["--dtype", "float16"]));
    assert!(args.windows(2).any(|pair| pair == ["--max-num-seqs", "2"]));
    assert!(fixture.run("down").await.status.success());
    // A new tested combination belongs in the child and selects a new runtime.
    recipe["runtime"]["python"] = "3.13".into();
    for name in ["vllm", "vllm-metal"] {
        recipe["runtime"][name]["version"] = "0.35.0".into();
        let wheel = recipe["runtime"][name]["wheel"]
            .as_str()
            .unwrap()
            .replace("0.34.0", "0.35.0")
            .replace("cp312", "cp313");
        recipe["runtime"][name]["wheel"] = wheel.into();
        recipe["runtime"][name]["sha256"] = "c".repeat(64).into();
    }
    fs::write(&recipe_path, toml::to_string(&recipe).unwrap()).unwrap();
    assert!(fixture.run("load").await.status.success());
    assert_ne!(fixture.runtime(), original_runtime);
    let project: toml::Value =
        toml::from_str(&fs::read_to_string(fixture.runtime().join("pyproject.toml")).unwrap())
            .unwrap();
    assert_eq!(
        project["project"]["requires-python"].as_str(),
        Some("==3.13.*")
    );
    assert!(
        project["project"]["dependencies"][0]
            .as_str()
            .unwrap()
            .contains("/v0.35.0/")
    );
    let versions: Vec<String> = serde_json::from_str(
        &fs::read_to_string(fixture.home.path().join("runtime-versions.json")).unwrap(),
    )
    .unwrap();
    assert_eq!(versions, ["0.35.0", "0.35.0"]);
    assert!(fixture.run("down").await.status.success());
    fs::remove_file(&parent_path).unwrap();
    recipe["runtime"].as_table_mut().unwrap().remove("pytorch");
    recipe["runtime"]["exclude-triton"] = false.into();
    recipe.as_table_mut().unwrap().remove("server");
    fs::write(&recipe_path, toml::to_string(&recipe).unwrap()).unwrap();
    assert!(fixture.run("load").await.status.success());
    let project: toml::Value =
        toml::from_str(&fs::read_to_string(fixture.runtime().join("pyproject.toml")).unwrap())
            .unwrap();
    assert!(project["tool"]["uv"].get("override-dependencies").is_none());
    assert!(project["tool"]["uv"].get("exclude-dependencies").is_none());
    assert!(project["tool"]["uv"].get("sources").is_none());
    let args: Vec<String> = serde_json::from_str(
        &fs::read_to_string(fixture.home.path().join("engine-args.json")).unwrap(),
    )
    .unwrap();
    assert!(args.windows(2).any(|pair| pair == ["--dtype", "auto"]));
    assert!(args.windows(2).any(|pair| pair == ["--max-num-seqs", "1"]));
    for flag in [
        "--max-model-len",
        "--gpu-memory-utilization",
        "--default-chat-template-kwargs",
        "--reasoning-parser",
    ] {
        assert!(
            !args.contains(&flag.into()),
            "model-specific option should be omitted: {flag}"
        );
    }
    fixture.finish().await;
}

#[tokio::test]
async fn recipes_cannot_choose_executable_code_or_escape_the_parent() {
    let fixture = Fixture::new().await;
    let path = fixture.home.path().join("cookbooks/models/lfm3/lfm3.toml");
    let mut baseline: toml::Value =
        toml::from_str(include_str!("../cookbooks/models/lfm3/lfm3.toml")).unwrap();
    let parent: toml::Value =
        toml::from_str(include_str!("../cookbooks/engines/vllm-metal.toml")).unwrap();
    baseline["runtime"] = parent["tool"]["cook"]["runtime"].clone();
    let mut cases = vec![];
    for field in [
        "args",
        "module",
        "env",
        "host",
        "trust-remote-code",
        "middleware",
        "reasoning-parser-plugin",
        "allowed-local-media-path",
    ] {
        let mut invalid = baseline.clone();
        invalid["server"]
            .as_table_mut()
            .unwrap()
            .insert(field.into(), "untrusted".into());
        cases.push(invalid);
    }
    for parent in [
        "../vllm-metal.toml",
        "../engines/vllm-metal.toml",
        "/tmp/untrusted.toml",
        "https://untrusted.invalid/engine",
    ] {
        let mut invalid = baseline.clone();
        invalid["extends"] = parent.into();
        cases.push(invalid);
    }
    for id in [
        "../local-model",
        "https://untrusted.invalid/model",
        "--trust-remote-code",
        "owner/../model",
    ] {
        let mut invalid = baseline.clone();
        invalid["model"]["id"] = id.into();
        cases.push(invalid);
    }
    let mut invalid = baseline.clone();
    invalid["model"]["revision"] = "main".into();
    cases.push(invalid);
    for (field, value) in [
        ("version", "0.34.0;untrusted"),
        ("wheel", "../../untrusted.whl"),
        ("wheel", "https://untrusted.invalid/vllm.whl"),
        ("sha256", "unverified"),
    ] {
        let mut invalid = baseline.clone();
        invalid["runtime"]["vllm"][field] = value.into();
        cases.push(invalid);
    }
    let mut invalid = baseline.clone();
    invalid["runtime"]["pytorch"]["index"] = "https://untrusted.invalid/simple".into();
    cases.push(invalid);
    for (name, value) in [
        ("thinking", false.into()),
        ("dtype", "int8".into()),
        ("max-num-seqs", 0.into()),
        ("max-num-seqs", 129.into()),
        ("gpu-memory-utilization", f64::NAN.into()),
        ("gpu-memory-utilization", 1.0.into()),
        ("max-model-len", 0.into()),
        ("startup-timeout-secs", 99999.into()),
    ] {
        let mut invalid = baseline.clone();
        invalid["server"]
            .as_table_mut()
            .unwrap()
            .insert(name.into(), value);
        cases.push(invalid);
    }
    let mut invalid = baseline.clone();
    invalid
        .as_table_mut()
        .unwrap()
        .insert("project".into(), toml::Table::new().into());
    cases.push(invalid);
    for recipe in cases {
        fs::write(&path, toml::to_string(&recipe).unwrap()).unwrap();
        let result = fixture.run("load").await;
        assert!(!result.status.success(), "{recipe}");
    }
    assert!(!fixture.home.path().join("syncs").exists());
    fs::write(&path, toml::to_string(&baseline).unwrap()).unwrap();
    let parent_path = fixture
        .home
        .path()
        .join("cookbooks/engines/vllm-metal.toml");
    let mut parent: toml::Value =
        toml::from_str(include_str!("../cookbooks/engines/vllm-metal.toml")).unwrap();
    parent["project"].as_table_mut().unwrap().insert(
        "dependencies".into(),
        vec![toml::Value::from("untrusted-package")].into(),
    );
    fs::write(&parent_path, toml::to_string(&parent).unwrap()).unwrap();
    let result = fixture.run("load").await;
    assert!(!result.status.success());
    assert!(String::from_utf8_lossy(&result.stderr).contains("protected"));
    assert!(!fixture.home.path().join("syncs").exists());
    fixture.finish().await;
}

#[tokio::test]
async fn local_api_works_without_a_key_and_rejects_unsafe_recipe_files() {
    use std::os::unix::fs::symlink;
    let fixture = Fixture::new().await;
    let path = fixture.home.path().join("cookbooks/models/lfm3/lfm3.toml");
    let target = fixture.home.path().join("other.toml");
    fs::rename(&path, &target).unwrap();
    symlink(&target, &path).unwrap();
    assert!(!fixture.run("load").await.status.success());
    fs::remove_file(&path).unwrap();
    fs::rename(&target, &path).unwrap();
    fs::set_permissions(&path, fs::Permissions::from_mode(0o666)).unwrap();
    assert!(!fixture.run("load").await.status.success());
    fs::set_permissions(&path, fs::Permissions::from_mode(0o600)).unwrap();
    assert!(fixture.run("load").await.status.success());
    assert!(!fixture.home.path().join("api-key").exists());
    assert_eq!(
        fs::metadata(fixture.home.path().join("control.sock"))
            .unwrap()
            .permissions()
            .mode()
            & 0o777,
        0o600
    );
    let endpoint = format!("http://127.0.0.1:{}/v1/models", fixture.port);
    let client = reqwest::Client::builder().no_proxy().build().unwrap();
    assert_eq!(
        client.get(&endpoint).send().await.unwrap().status(),
        reqwest::StatusCode::OK
    );
    assert_eq!(
        client
            .get(&endpoint)
            .header("Origin", "https://untrusted.invalid")
            .send()
            .await
            .unwrap()
            .status(),
        reqwest::StatusCode::FORBIDDEN
    );
    for path in [
        "/metrics",
        "/version",
        "/collective_rpc",
        "/tokenize",
        "/docs",
        "/v1/load_lora_adapter",
    ] {
        let url = format!("http://127.0.0.1:{}{path}", fixture.port);
        assert_eq!(
            client.get(&url).send().await.unwrap().status(),
            reqwest::StatusCode::NOT_FOUND
        );
        assert_eq!(
            client.post(&url).send().await.unwrap().status(),
            reqwest::StatusCode::NOT_FOUND
        );
    }
    assert!(
        client
            .post(format!(
                "http://127.0.0.1:{}/v1/chat/completions",
                fixture.port
            ))
            .send()
            .await
            .unwrap()
            .status()
            .is_success()
    );
    fixture.finish().await;
}

#[tokio::test]
async fn local_parent_files_cannot_register_a_new_engine() {
    let fixture = Fixture::empty().await;
    let home = fixture.home.path();
    fs::write(
        home.join("cookbooks/engines/other.toml"),
        include_str!("../cookbooks/engines/vllm-metal.toml"),
    )
    .unwrap();
    let mut recipe: toml::Value =
        toml::from_str(include_str!("../cookbooks/models/lfm3/lfm3.toml")).unwrap();
    recipe["extends"] = "other.toml".into();
    fs::write(
        home.join("cookbooks/models/lfm3/lfm3.toml"),
        toml::to_string(&recipe).unwrap(),
    )
    .unwrap();

    for verb in ["pull", "up"] {
        let output = fixture.run(verb).await;
        assert!(!output.status.success());
        assert!(String::from_utf8_lossy(&output.stderr).contains("unsupported engine definition"));
    }
    assert!(!home.join("models").exists());
    assert!(!home.join("runtimes").exists());
    fixture.finish().await;
}

#[tokio::test]
async fn controller_checks_the_clients_full_recipe_version_before_download() {
    use tokio::io::{AsyncBufReadExt, BufReader};
    let fixture = Fixture::empty().await;
    let mut stream = tokio::net::UnixStream::connect(fixture.home.path().join("control.sock"))
        .await
        .unwrap();
    let request = serde_json::json!({"model": {
        "model": "lfm3", "action": "pull", "recipe_version": format!("sha256:{}", "0".repeat(64))
    }});
    stream
        .write_all(format!("{request}\n").as_bytes())
        .await
        .unwrap();
    let mut response = String::new();
    timeout(
        Duration::from_secs(5),
        BufReader::new(stream).read_line(&mut response),
    )
    .await
    .unwrap()
    .unwrap();
    let result: serde_json::Value = serde_json::from_str(&response).unwrap();
    assert_eq!(result["ok"], false);
    assert!(
        result["message"]
            .as_str()
            .unwrap()
            .contains("version mismatch")
    );
    assert!(!fixture.home.path().join("models").exists());
    fixture.finish().await;
}

#[tokio::test]
async fn cookbook_path_loads_the_draft_directly_and_picks_up_edits_after_down() {
    let fixture = Fixture::new().await;
    let drafts = tempfile::tempdir().unwrap();
    let group = drafts.path().join("models/lfm3");
    let engines = drafts.path().join("engines");
    fs::create_dir_all(&group).unwrap();
    fs::create_dir(&engines).unwrap();
    fs::write(
        engines.join("vllm-metal.toml"),
        concat!(
            "# Draft parent\n",
            include_str!("../cookbooks/engines/vllm-metal.toml")
        ),
    )
    .unwrap();
    let path = group.join("lfm3.toml");
    let original = include_str!("../cookbooks/models/lfm3/lfm3.toml");
    let draft = original.replace("max-model-len = 8192", "max-model-len = 4096");
    fs::write(&path, &draft).unwrap();

    let up = fixture
        .client("up")
        .current_dir(&group)
        .args(["lfm3.toml", "hello"])
        .output()
        .await
        .unwrap();
    assert!(up.status.success(), "{up:?}");
    assert_eq!(up.stdout, b"reply: hello\n");
    let first = fixture.catalog().await;
    assert_eq!(first[0]["name"], "lfm3");
    assert_eq!(first[0]["context_length"], 4096);
    assert_eq!(first[0]["custom_source"], true);
    assert!(fixture.cached_snapshot().join("complete.json").exists());

    // An absolute path must pick up the same parent file as the bare filename.
    let same = fixture.client("up").arg(&path).output().await.unwrap();
    assert!(same.status.success(), "{same:?}");
    fs::write(&path, draft.replace("4096", "2048")).unwrap();
    let conflict = fixture.client("up").arg(&path).output().await.unwrap();
    assert!(!conflict.status.success());
    assert!(String::from_utf8_lossy(&conflict.stderr).contains("cook down lfm3"));
    assert!(fixture.run("down").await.status.success());
    let reload = fixture
        .client("up")
        .env("HOME", drafts.path())
        .arg("~/models/lfm3/lfm3.toml")
        .output()
        .await
        .unwrap();
    assert!(reload.status.success(), "{reload:?}");
    let second = fixture.catalog().await;
    assert_eq!(second[0]["context_length"], 2048);
    assert_ne!(first[0]["recipe_version"], second[0]["recipe_version"]);
    assert!(!fixture.home.path().join("recipes").exists());
    assert_eq!(
        fs::read_to_string(fixture.home.path().join("cookbooks/models/lfm3/lfm3.toml")).unwrap(),
        original
    );
    fixture.finish().await;
}

#[tokio::test]
async fn cookbook_path_errors_stay_local_and_pull_requires_a_name() {
    let drafts = tempfile::tempdir().unwrap();
    let home = drafts.path().join("state");
    fs::write(drafts.path().join("bad.toml"), "invalid = [").unwrap();
    fs::write(
        drafts.path().join("escape.toml"),
        include_str!("../cookbooks/models/lfm3/lfm3.toml")
            .replace("vllm-metal.toml", "../other.toml"),
    )
    .unwrap();
    for (args, expected) in [
        (vec!["up", "./missing"], "cookbook not found"),
        (vec!["up", "bad.toml"], "invalid cookbook"),
        (vec!["up", "./escape.toml"], "unsupported engine definition"),
        (vec!["pull", "bad.toml"], "cook up <path>"),
        (vec!["up", "--local", "./missing"], "unexpected argument"),
        (vec!["pull", "--local", "lfm3"], "unexpected argument"),
        (
            vec![
                "up",
                "bad.toml",
                "--url",
                "http://127.0.0.1:1",
                "--insecure",
            ],
            "cannot be used with --url",
        ),
    ] {
        let output = Command::new(env!("CARGO_BIN_EXE_cook"))
            .args(args)
            .current_dir(drafts.path())
            .env("COOK_HOME", &home)
            .env("HTTPS_PROXY", "http://127.0.0.1:1")
            .output()
            .await
            .unwrap();
        assert!(!output.status.success(), "{output:?}");
        let error = String::from_utf8_lossy(&output.stderr).to_lowercase();
        assert!(error.contains(expected), "{error}");
        assert!(!home.join("recipes").exists());
        assert!(!home.join("control.sock").exists());
    }
}

#[tokio::test]
async fn recipe_pins_check_local_definitions_and_active_workers_without_replacing_weights() {
    let fixture = Fixture::new().await;
    assert!(fixture.run("pull").await.status.success());
    let snapshot = fixture.cached_snapshot();
    let manifest = fs::read(snapshot.join("complete.json")).unwrap();
    let catalog = fixture.catalog().await;
    let version = catalog[0]["recipe_version"].as_str().unwrap();
    let short = &version.strip_prefix("sha256:").unwrap()[..12];

    let pull = fixture
        .server_command("pull")
        .arg(format!("lfm3@{version}"))
        .output()
        .await
        .unwrap();
    assert!(pull.status.success(), "{pull:?}");
    let loaded = fixture.up(&format!("lfm3@{short}")).await;
    assert!(loaded.status.success(), "{loaded:?}");
    assert_eq!(fixture.loaded().await, ["lfm3"]);

    let parent = fixture
        .home
        .path()
        .join("cookbooks/engines/vllm-metal.toml");
    fs::write(
        parent,
        concat!(
            include_str!("../cookbooks/engines/vllm-metal.toml"),
            "\n# New comment\n"
        ),
    )
    .unwrap();
    let stale = fixture.up(&format!("lfm3@{short}")).await;
    assert!(!stale.status.success());
    assert!(String::from_utf8_lossy(&stale.stderr).contains("version mismatch"));
    // A changed local file still requires an explicit stop. A named load
    // keeps the installed version and only recommends a pull.
    let conflict = fixture.run("up").await;
    assert!(!conflict.status.success());
    assert!(String::from_utf8_lossy(&conflict.stderr).contains("cook down lfm3"));
    let same = fixture.up("lfm3").await;
    assert!(same.status.success(), "{same:?}");
    let notice = String::from_utf8_lossy(&same.stderr);
    assert!(notice.contains("new cookbook version") && notice.contains("cook pull lfm3"));
    assert_eq!(fixture.catalog().await[0]["recipe_version"], version);
    assert!(fixture.run("down").await.status.success());
    let stale = fixture
        .server_command("pull")
        .arg(format!("lfm3@{version}"))
        .output()
        .await
        .unwrap();
    assert!(!stale.status.success());
    assert!(String::from_utf8_lossy(&stale.stderr).contains("version mismatch"));
    assert!(fixture.run("pull").await.status.success());
    let updated = fixture.catalog().await;
    assert_ne!(updated[0]["recipe_version"], version);
    assert_eq!(updated[0]["revision"], catalog[0]["revision"]);
    assert_eq!(fs::read(snapshot.join("complete.json")).unwrap(), manifest);
    fixture.finish().await;
}

#[tokio::test]
async fn pull_rechecks_engine_compatibility_on_cached_snapshots() {
    let fixture = Fixture::new().await;
    let home = fixture.home.path();
    assert!(fixture.run("pull").await.status.success());
    let snapshot = fixture.cached_snapshot();
    assert!(snapshot.join("complete.json").is_file());

    // Keep the manifest size valid so the second pull takes the cache-hit path.
    let config = snapshot.join("config.json");
    let original = fs::read_to_string(&config).unwrap();
    let changed = original.replace("Lfm3ForCausalLM", "Lfm4ForCausalLM");
    assert_ne!(original, changed);
    assert_eq!(original.len(), changed.len());
    fs::write(config, changed).unwrap();
    let output = fixture.run("pull").await;
    assert!(!output.status.success());
    assert!(String::from_utf8_lossy(&output.stderr).contains("LFM3 text architecture"));
    assert!(!home.join("runtimes").exists());
    let event: serde_json::Value =
        serde_json::from_slice(&fs::read(home.join("logs/lfm3.jsonl")).unwrap()).unwrap();
    assert_eq!(event["engine"], "vllm-metal");
    assert_eq!(event["code"], "download_failed");
    fixture.finish().await;
}

#[tokio::test]
async fn checkpoint_metadata_cannot_load_custom_python_or_external_weight_paths() {
    let fixture = Fixture::new().await;
    let baseline = serde_json::json!({"model_type":"lfm3", "architectures":["Lfm3ForCausalLM"]});
    let mut cases = vec![];
    let mut config = baseline.clone();
    config["model_file"] = "malicious.py".into();
    cases.push(config);
    let mut config = baseline.clone();
    config["text_config"] = serde_json::json!({"model_file":"malicious.py"});
    cases.push(config);
    let mut config = baseline.clone();
    config["architectures"] = serde_json::json!(["CustomModel"]);
    cases.push(config);
    for config in cases {
        fs::write(
            fixture.cached_snapshot().join("config.json"),
            config.to_string(),
        )
        .unwrap();
        assert!(!fixture.run("load").await.status.success());
        assert!(!fixture.home.path().join("launches").exists());
    }
    fs::write(
        fixture.cached_snapshot().join("config.json"),
        baseline.to_string(),
    )
    .unwrap();
    fs::write(
        fixture
            .cached_snapshot()
            .join("model.safetensors.index.json"),
        serde_json::json!({"weight_map":{"weight":"../../outside.safetensors"}}).to_string(),
    )
    .unwrap();
    assert!(!fixture.run("load").await.status.success());
    assert!(!fixture.home.path().join("launches").exists());
    fs::write(
        fixture
            .cached_snapshot()
            .join("model.safetensors.index.json"),
        serde_json::json!({"weight_map":{"weight":"model.safetensors"}}).to_string(),
    )
    .unwrap();
    assert!(fixture.run("load").await.status.success());
    fixture.finish().await;
}

#[tokio::test]
async fn gateway_proxies_both_protocols_over_a_private_socket_without_python_injection() {
    let fixture = Fixture::new().await;
    assert!(fixture.run("load").await.status.success());
    let socket = fixture.home.path().join("e0.sock");
    assert_eq!(
        fs::metadata(&socket).unwrap().permissions().mode() & 0o777,
        0o600
    );
    let site = fixture.runtime().join(".venv/lib/python3.12/site-packages");
    assert!(!site.join("cook_guard.py").exists());
    assert!(!site.join("cook_model.py").exists());
    let args: Vec<String> = serde_json::from_str(
        &fs::read_to_string(fixture.home.path().join("engine-args.json")).unwrap(),
    )
    .unwrap();
    assert!(args.contains(&"--uds".into()));
    assert!(!args.contains(&"--port".into()));
    assert!(!args.contains(&"--host".into()));
    assert!(!args.contains(&"--middleware".into()));
    let client = reqwest::Client::builder()
        .no_proxy()
        .redirect(reqwest::redirect::Policy::none())
        .build()
        .unwrap();
    let direct = reqwest::Client::builder()
        .unix_socket(socket.as_path())
        .no_proxy()
        .build()
        .unwrap();
    // Direct requests to the private engine still need its per-launch token.
    assert_eq!(
        direct
            .get("http://engine/v1/models")
            .send()
            .await
            .unwrap()
            .status(),
        401
    );
    let base = format!("http://127.0.0.1:{}", fixture.port);
    let body = "{ \"model\": \"lfm3\", \"messages\": [], \"max_tokens\": 10 }\n";
    for path in [
        "/v1/chat/completions",
        "/v1/completions",
        "/v1/responses",
        "/v1/messages",
        "/v1/messages/count_tokens",
    ] {
        let response = client
            .post(format!("{base}{path}?test=unchanged"))
            .header("content-type", "application/json")
            .header("anthropic-version", "2023-06-01")
            .header("anthropic-beta", "test-feature")
            .header("cookie", "private-client-cookie")
            .header("x-forwarded-for", "untrusted")
            .header("connection", "x-client-hop")
            .header("x-client-hop", "do-not-forward")
            .body(body)
            .send()
            .await
            .unwrap();
        assert_eq!(response.status(), 200, "{path}");
        assert_eq!(response.headers()["x-request-id"], "engine-request");
        assert!(!response.headers().contains_key("x-private-hop"));
        assert!(!response.headers().contains_key("set-cookie"));
        let echoed: serde_json::Value = response.json().await.unwrap();
        assert_eq!(echoed["body"], body);
        assert_eq!(echoed["path"], format!("{path}?test=unchanged"));
        let headers = echoed["headers"].as_object().unwrap();
        assert_eq!(headers["anthropic-version"], "2023-06-01");
        assert_eq!(headers["anthropic-beta"], "test-feature");
        assert!(!headers.contains_key("x-api-key"));
        assert!(!headers.contains_key("cookie"));
        assert!(!headers.contains_key("x-forwarded-for"));
        assert!(!headers.contains_key("x-client-hop"));
    }
    // SDKs may insist on sending a placeholder. Discard all client credentials.
    let echoed: serde_json::Value = client
        .post(format!("{base}/v1/messages"))
        .bearer_auth("sdk-placeholder")
        .header("x-api-key", "unused")
        .header("x-api-key", "another")
        .send()
        .await
        .unwrap()
        .error_for_status()
        .unwrap()
        .json()
        .await
        .unwrap();
    let headers = echoed["headers"].as_object().unwrap();
    assert!(!headers.contains_key("x-api-key"));
    assert_ne!(headers["authorization"], "Bearer sdk-placeholder");

    let denied = client
        .post(format!("{base}/v1/messages"))
        .header("Origin", "https://untrusted.invalid")
        .send()
        .await
        .unwrap();
    assert_eq!(denied.status(), 403);
    assert_eq!(
        denied.json::<serde_json::Value>().await.unwrap()["error"]["type"],
        "permission_error"
    );
    let error = client
        .post(format!("{base}/v1/messages"))
        .header("x-test-status", "429")
        .body("original")
        .send()
        .await
        .unwrap();
    assert_eq!(error.status(), 429);
    assert_eq!(
        error.json::<serde_json::Value>().await.unwrap()["body"],
        "original"
    );
    let redirect = client
        .post(format!("{base}/v1/messages"))
        .header("x-test-status", "302")
        .header("x-test-redirect", "1")
        .send()
        .await
        .unwrap();
    assert_eq!(redirect.status(), 302);
    for path in [
        "/v1/messages/../load_lora_adapter",
        "/v1/messages%2fcount_tokens",
        "/v1/messages/",
        "/openapi.json",
    ] {
        assert_eq!(
            client
                .post(format!("{base}{path}"))
                .send()
                .await
                .unwrap()
                .status(),
            404
        );
    }
    fixture.finish().await;
    assert!(!socket.exists());
}

#[tokio::test]
async fn native_inference_json_is_forwarded_byte_for_byte_including_nulls() {
    let fixture = Fixture::new().await;
    assert!(fixture.run("load").await.status.success());
    let client = reqwest::Client::builder().no_proxy().build().unwrap();
    for (path, expected) in [
        (
            "/v1/chat/completions",
            "{ \"id\":\"chatcmpl_test\",\"object\":\"chat.completion\",\"created\":1,\"model\":\"lfm3\",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":\"hello\",\"refusal\":null},\"finish_reason\":\"stop\",\"logprobs\":null}],\"usage\":{\"prompt_tokens\":5,\"completion_tokens\":1,\"total_tokens\":6} }\n",
        ),
        (
            "/v1/messages",
            "{ \"id\":\"msg_test\",\"type\":\"message\",\"role\":\"assistant\",\"model\":\"lfm3\",\"content\":[{\"type\":\"text\",\"text\":\"hello\"}],\"stop_reason\":\"end_turn\",\"stop_sequence\":null,\"usage\":{\"input_tokens\":5,\"output_tokens\":1} }\n",
        ),
    ] {
        let response = client
            .post(format!("http://127.0.0.1:{}{path}", fixture.port))
            .header("x-test-native", "1")
            .send()
            .await
            .unwrap();
        assert_eq!(response.status(), 200);
        assert_eq!(response.text().await.unwrap(), expected);
    }
    let response = client
        .post(format!(
            "http://127.0.0.1:{}/v1/chat/completions",
            fixture.port
        ))
        .header("x-test-native", "error")
        .header("x-test-status", "400")
        .send()
        .await
        .unwrap();
    assert_eq!(response.status(), 400);
    assert_eq!(
        response.text().await.unwrap(),
        "{ \"error\": {\"message\":\"native problem\",\"type\":\"invalid_request_error\",\"param\":null,\"code\":\"invalid_parameter\"} }\n"
    );
    fixture.finish().await;
}

#[tokio::test]
async fn gateway_streams_events_before_the_engine_finishes() {
    let fixture = Fixture::new().await;
    assert!(fixture.run("load").await.status.success());
    let client = reqwest::Client::builder().no_proxy().build().unwrap();
    for path in ["/v1/chat/completions", "/v1/messages"] {
        let mut response = client
            .post(format!("http://127.0.0.1:{}{path}", fixture.port))
            .header("x-test-stream", "1")
            .body(r#"{"model":"lfm3","stream":true}"#)
            .send()
            .await
            .unwrap();
        assert_eq!(response.status(), 200);
        assert_eq!(response.headers()["content-type"], "text/event-stream");
        let first = timeout(Duration::from_secs(2), response.chunk())
            .await
            .unwrap()
            .unwrap()
            .unwrap();
        assert_eq!(
            first.as_ref(),
            b"event: message_start\ndata: {\"type\":\"message_start\"}\n\n"
        );
        fs::write(fixture.home.path().join("release-stream"), "").unwrap();
        assert_eq!(
            response.bytes().await.unwrap().as_ref(),
            b"event: message_stop\ndata: {\"type\":\"message_stop\"}\n\n"
        );
        fs::remove_file(fixture.home.path().join("release-stream")).unwrap();
    }
    // Stop must also close a stream which has not finished.
    let mut response = client
        .post(format!("http://127.0.0.1:{}/v1/messages", fixture.port))
        .header("x-test-stream", "1")
        .send()
        .await
        .unwrap();
    response.chunk().await.unwrap().unwrap();
    assert!(fixture.run("down").await.status.success());
    let result = timeout(Duration::from_secs(2), response.bytes()).await;
    assert!(result.is_ok(), "stop left an active stream hanging");
    fixture.finish().await;
}

#[tokio::test]
async fn qwen_pull_tracks_both_snapshots_without_installing_splash() {
    let fixture = Fixture::new().await;
    let home = fixture.home.path();
    let recipe: toml::Value =
        toml::from_str(include_str!("../cookbooks/models/qwen4/qwen4-splash.toml")).unwrap();
    let snapshot = |key: &str| {
        home.join("models")
            .join(recipe[key]["id"].as_str().unwrap())
            .join(recipe[key]["revision"].as_str().unwrap())
    };
    let target = snapshot("model");
    let draft = snapshot("draft");
    Fixture::seed_snapshot(&target);
    fs::write(
        target.join("config.json"),
        serde_json::json!({
            "model_type":"qwen4_moe","architectures":["Qwen4MoeForConditionalGeneration"],
            "quantization":{"bits":4,"mode":"affine"},
            "text_config":{"hidden_size":2048,"num_hidden_layers":40,"vocab_size":248320}
        })
        .to_string(),
    )
    .unwrap();
    fs::create_dir_all(&draft).unwrap();
    fs::write(
        draft.join("config.json"),
        serde_json::json!({
            "architectures":["DFlash2DraftModel"],"hidden_size":2048,"vocab_size":248320,
            "dflash_config":{"block_size":8,"target_layer_ids":[19,23,27,31,35]}
        })
        .to_string(),
    )
    .unwrap();
    for file in ["model.safetensors.index.json", "model.safetensors"] {
        fs::copy(target.join(file), draft.join(file)).unwrap();
    }
    for cached in [false, true] {
        let output = fixture
            .server_command("pull")
            .arg("qwen4")
            .output()
            .await
            .unwrap();
        assert!(output.status.success(), "{output:?}");
        assert_eq!(
            fixture.pull_notice(&output) == "qwen4 is already downloaded\n",
            cached
        );
        assert!(target.join("complete.json").exists() && draft.join("complete.json").exists());
        assert!(!home.join("runtimes").exists());
    }
    assert!(fixture.run("up").await.status.success());
    let output = fixture
        .server_command("models")
        .arg("--json")
        .output()
        .await
        .unwrap();
    let models: Vec<serde_json::Value> = serde_json::from_slice(&output.stdout).unwrap();
    let qwen = models.iter().find(|m| m["name"] == "qwen4").unwrap();
    assert_eq!(qwen["engine"], "splash");
    assert_eq!(qwen["parameter_size"], "35B");
    assert_eq!(qwen["loaded"], false);
    assert_eq!(qwen["context_length"], 32768);
    assert_eq!(qwen["draft"]["id"], recipe["draft"]["id"].as_str().unwrap());
    let lfm = models.iter().find(|m| m["name"] == "lfm3").unwrap();
    assert_eq!(lfm["loaded"], true);
    // Switching to MLX-VLM reuses the main snapshot and drops the Splash draft.
    let group = home.join("cookbooks/models/qwen4");
    fs::create_dir_all(&group).unwrap();
    fs::write(
        group.join("qwen4-splash.toml"),
        include_str!("../cookbooks/models/qwen4/qwen4-mlx.toml"),
    )
    .unwrap();
    let update = fixture
        .server_command("pull")
        .arg("qwen4")
        .output()
        .await
        .unwrap();
    assert!(update.status.success(), "{update:?}");
    assert!(target.join("complete.json").exists());
    assert!(!draft.exists());
    assert!(fixture.remove("qwen4").await.status.success());
    assert!(!target.exists() && !draft.exists());
    assert!(home.join("e0.sock").exists());
    fixture.finish().await;
}

#[tokio::test]
async fn startup_oom_evicts_one_idle_model_per_retry_in_lru_order() {
    let fixture = Fixture::new().await;
    let home = fixture.home.path();
    for name in ["second", "third", "fourth"] {
        fixture.alias(name);
    }
    assert!(fixture.up("lfm3").await.status.success());
    let first = pid(&home.join("engine.pid"));
    assert!(fixture.up("second").await.status.success());
    let second = pid(&home.join("engine.pid"));
    // Use only the gateway to refresh lfm3's position in the eviction order.
    reqwest::Client::builder()
        .no_proxy()
        .build()
        .unwrap()
        .post(format!("http://127.0.0.1:{}/v1/completions", fixture.port))
        .json(&serde_json::json!({"model": "lfm3"}))
        .send()
        .await
        .unwrap()
        .error_for_status()
        .unwrap()
        .bytes()
        .await
        .unwrap();

    fs::write(
        home.join("third.failures"),
        "RuntimeError: MPS backend out of memory",
    )
    .unwrap();
    let result = fixture.up("third").await;
    assert!(result.status.success(), "{result:?}");
    assert_eq!(fixture.loaded().await, ["lfm3", "third"]);
    assert!(alive(first) && !alive(second));
    assert_eq!(
        fs::read_to_string(home.join("syncs"))
            .unwrap()
            .lines()
            .count(),
        3
    );

    fs::write(
        home.join("fourth.failures"),
        "MemoryError: insufficient memory\nRuntimeError: Metal out of memory",
    )
    .unwrap();
    assert!(fixture.up("fourth").await.status.success());
    assert_eq!(fixture.loaded().await, ["fourth"]);
    assert!(!alive(first));
    let log = fs::read_to_string(home.join("fourth.log")).unwrap();
    assert!(log.find("Unloaded lfm3").unwrap() < log.find("Unloaded third").unwrap());
    assert_eq!(
        fs::read_to_string(home.join("syncs"))
            .unwrap()
            .lines()
            .count(),
        4
    );
    assert!(fixture.cached_snapshot().join("complete.json").exists());
    fixture.finish().await;
}

#[tokio::test]
async fn startup_oom_stops_when_no_idle_models_remain_or_the_error_changes() {
    let fixture = Fixture::new().await;
    let home = fixture.home.path();
    fixture.alias("second");
    fixture.alias("target");
    let (first, second) = tokio::join!(fixture.up("lfm3"), fixture.up("second"));
    assert!(first.status.success() && second.status.success());
    // Either start may win the race. Make "second" most recent.
    assert!(fixture.up("second").await.status.success());
    let failures = home.join("target.failures");
    fs::write(home.join("target.log"), "old out of memory\n").unwrap();
    fs::write(&failures, "bad configuration").unwrap();
    assert!(!fixture.up("target").await.status.success());
    assert_eq!(fixture.loaded().await, ["lfm3", "second"]);
    fs::write(&failures, "out of memory\ninvalid tokenizer").unwrap();
    assert!(!fixture.up("target").await.status.success());
    assert_eq!(fixture.loaded().await, ["second"]);
    fs::write(&failures, "out of memory\nout of memory\nextra attempt").unwrap();
    let failed = fixture.up("target").await;
    assert!(!failed.status.success());
    assert!(String::from_utf8_lossy(&failed.stderr).contains("Not enough memory"));
    assert!(fixture.loaded().await.is_empty());
    assert_eq!(fs::read_to_string(&failures).unwrap(), "extra attempt");
    fixture.finish().await;
}

#[tokio::test]
async fn startup_oom_cannot_interrupt_a_stream() {
    let fixture = Fixture::new().await;
    let home = fixture.home.path();
    fixture.alias("target");
    assert!(fixture.up("lfm3").await.status.success());
    let client = reqwest::Client::builder().no_proxy().build().unwrap();
    let mut stream = client
        .post(format!("http://127.0.0.1:{}/v1/messages", fixture.port))
        .header("x-test-stream", "1")
        .json(&serde_json::json!({"model":"lfm3","stream":true}))
        .send()
        .await
        .unwrap();
    assert!(stream.chunk().await.unwrap().is_some());
    fixture.alias("idle");
    assert!(fixture.up("idle").await.status.success());
    let live = fixture.catalog().await;
    assert_eq!(live[0]["name"], "idle");
    assert_eq!(live[0]["status"], "idle");
    assert_eq!(live[1]["name"], "lfm3");
    assert_eq!(live[1]["status"], "busy");
    assert!(live[1]["ready_at"].is_number());
    let listing = fixture.server_command("models").output().await.unwrap();
    assert!(listing.status.success());
    let table = String::from_utf8(listing.stdout).unwrap();
    assert_eq!(
        table
            .matches(&format!("http://127.0.0.1:{}/v1", fixture.port))
            .count(),
        1
    );
    assert!(
        table
            .lines()
            .any(|row| row.starts_with("lfm3 ") && row.contains("busy"))
    );
    fs::write(home.join("target.failures"), "out of memory\nout of memory").unwrap();
    // The older model is busy. Evict the newer one, then stop retrying.
    assert!(!fixture.up("target").await.status.success());
    assert_eq!(fixture.loaded().await, ["lfm3"]);
    fs::write(home.join("release-stream"), "").unwrap();
    assert!(stream.text().await.unwrap().contains("message_stop"));
    let released = fixture.catalog().await;
    let lfm3 = released.iter().find(|m| m["name"] == "lfm3").unwrap();
    assert_eq!(lfm3["status"], "idle");
    assert_eq!(lfm3["ready_at"], live[1]["ready_at"]);
    assert!(
        released
            .iter()
            .any(|m| m["name"] == "idle" && m["status"] == "stopped")
    );
    fs::write(home.join("target.failures"), "out of memory").unwrap();
    assert!(fixture.up("target").await.status.success());
    assert_eq!(fixture.loaded().await, ["target"]);
    fixture.finish().await;
}

#[path = "support/registry.rs"]
mod registry;
