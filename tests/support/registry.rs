use super::*;
use axum::{Json, Router, http::StatusCode, routing::post};
use serde_json::{Value, json};
use std::sync::{Arc, Mutex};
use tokio::io::{AsyncBufReadExt, AsyncReadExt};

fn bundle(child: &str, engine: &str) -> Value {
    catalog::bundle("lfm3", "lfm3", child, engine)
}

async fn request(fixture: &Fixture, verb: &str, name: &str, status: u16, body: &str) -> Output {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let base = format!("http://{}/preview", listener.local_addr().unwrap());
    let mut command = fixture.client(verb);
    command
        .args([name, "--url", &base, "--insecure"])
        .env("HF_TOKEN", "private-test-token");
    let serve = async {
        let (socket, _) = listener.accept().await.unwrap();
        let mut reader = tokio::io::BufReader::new(socket);
        let mut headers = String::new();
        loop {
            let n = reader.read_line(&mut headers).await.unwrap();
            assert_ne!(n, 0);
            if headers.ends_with("\r\n\r\n") {
                break;
            }
        }
        assert!(headers.starts_with("POST /preview/api/v1/resolve HTTP/1.1\r\n"));
        assert!(!headers.to_lowercase().contains("authorization:"));
        assert!(!headers.contains("private-test-token"));
        let size: usize = headers
            .lines()
            .find_map(|line| {
                line.to_ascii_lowercase()
                    .strip_prefix("content-length: ")?
                    .parse()
                    .ok()
            })
            .unwrap();
        let mut bytes = vec![0; size];
        reader.read_exact(&mut bytes).await.unwrap();
        let text = String::from_utf8(bytes).unwrap();
        assert!(
            !text.contains("private-test-token")
                && !text.contains(fixture.home.path().to_str().unwrap())
        );
        let request: Value = serde_json::from_str(&text).unwrap();
        assert_eq!(request["model"], name.split('@').next().unwrap());
        assert!(request.get("recipe").is_none());
        assert_eq!(request["client"]["version"], env!("CARGO_PKG_VERSION"));
        assert_eq!(
            request["version"].as_str(),
            name.split_once('@')
                .map(|(_, v)| v.trim_start_matches("sha256:"))
        );
        let hardware = &request["hardware"];
        assert_eq!(hardware["os"], std::env::consts::OS);
        assert_eq!(hardware["arch"], std::env::consts::ARCH);
        assert!(hardware["free_model_bytes"].is_u64());
        assert!(hardware["ram_bytes"].is_u64());
        assert!(!text.contains("available_ram_bytes"));
        assert!(!text.contains("available_vram_bytes"));
        if hardware["unified_memory"] == true {
            assert!(hardware["gpus"][0].get("vram_bytes").is_none());
        }
        let response = format!(
            "HTTP/1.1 {status} test\r\nLocation: {base}/other\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
            body.len()
        );
        reader
            .into_inner()
            .write_all(response.as_bytes())
            .await
            .unwrap();
        // A second fetch or an attempted redirect must not succeed.
        drop(listener);
    };
    let (result, ()) = timeout(Duration::from_secs(20), async {
        tokio::join!(command.output(), serve)
    })
    .await
    .unwrap();
    result.unwrap()
}

const CHILD: &str = include_str!("../../cookbooks/models/lfm3/lfm3.toml");
const ENGINE: &str = include_str!("../../cookbooks/engines/vllm-metal.toml");

#[tokio::test]
async fn run_reports_updates_and_pull_switches_on_the_next_idle_load() {
    let fixture = Fixture::new().await;
    let run = || {
        let mut cmd = fixture.client("run");
        cmd.args(["lfm3", "hi", "--url", &fixture.registry, "--insecure"]);
        async move { cmd.output().await.unwrap() }
    };
    let first = run().await;
    assert!(first.status.success(), "{first:?}");
    assert!(!String::from_utf8_lossy(&first.stderr).contains("cook pull"));
    let old = fixture.catalog().await[0]["recipe_version"].clone();
    let file = fixture.home.path().join("cookbooks/models/lfm3/lfm3.toml");
    let edited = CHILD.replace("max-model-len = 8192", "max-model-len = 4096");
    fs::write(&file, &edited).unwrap();
    for _ in 0..2 {
        let output = run().await;
        assert!(output.status.success(), "{output:?}");
        assert_eq!(output.stdout, b"reply: hi\n");
        let message = String::from_utf8_lossy(&output.stderr);
        assert!(
            message.contains("8192 to 4096") && message.contains("cook pull lfm3"),
            "{message}"
        );
        assert_eq!(fixture.catalog().await[0]["recipe_version"], old);
    }
    // Pull alongside an open stream. Do not terminate or mislabel it.
    let mut stream = reqwest::Client::builder()
        .no_proxy()
        .build()
        .unwrap()
        .post(format!("http://127.0.0.1:{}/v1/messages", fixture.port))
        .header("x-test-stream", "1")
        .send()
        .await
        .unwrap();
    stream.chunk().await.unwrap().unwrap();
    let pull = fixture.run("pull").await;
    assert!(pull.status.success(), "{pull:?}");
    assert!(fixture.pull_notice(&pull).contains("Updated lfm3"));
    let new = bundle(&edited, ENGINE)["version"].clone();
    let model = &fixture.catalog().await[0];
    assert_eq!(model["recipe_version"], new);
    assert_eq!(model["running_version"], old);
    let busy = run().await;
    assert!(!busy.status.success() && String::from_utf8_lossy(&busy.stderr).contains("busy"));
    fs::write(fixture.home.path().join("release-stream"), "").unwrap();
    assert!(stream.text().await.unwrap().contains("message_stop"));
    let updated = run().await;
    assert!(updated.status.success(), "{updated:?}");
    assert_eq!(updated.stdout, b"reply: hi\n");
    assert!(!String::from_utf8_lossy(&updated.stderr).contains("cook pull"));
    let model = &fixture.catalog().await[0];
    assert_eq!(model["running_version"], new);
    assert_eq!(model["context_length"], 4096);
    fixture.finish().await;
}

#[tokio::test]
async fn default_engine_change_is_advisory_even_when_the_model_is_stopped() {
    let fixture = Fixture::new().await;
    assert!(fixture.run("pull").await.status.success());
    let old = fixture.catalog().await[0]["recipe_version"].clone();
    fs::write(
        fixture.home.path().join("cookbooks/models/lfm3/lfm3.toml"),
        include_str!("../../cookbooks/models/qwen4/qwen4-mlx.toml"),
    )
    .unwrap();
    let result = fixture.up("lfm3").await;
    assert!(result.status.success(), "{result:?}");
    let message = String::from_utf8_lossy(&result.stderr);
    assert!(
        message.contains("default engine for lfm3 changed from vllm-metal to mlx-vlm"),
        "{message}"
    );
    assert!(message.contains("cook pull lfm3"));
    assert_eq!(fixture.catalog().await[0]["recipe_version"], old);
    assert!(!fixture.home.path().join("models/mlx-community").exists());
    fixture.finish().await;
}

#[tokio::test]
async fn failed_pull_preserves_the_installed_selection_until_the_new_weights_are_ready() {
    let fixture = Fixture::new().await;
    assert!(fixture.run("pull").await.status.success());
    let old = fixture.catalog().await[0]["recipe_version"].clone();
    fixture.add_small_recipe();
    let models = fixture.home.path().join("cookbooks/models");
    fs::copy(
        models.join("small/small.toml"),
        models.join("lfm3/lfm3.toml"),
    )
    .unwrap();
    let manifest = fixture
        .home
        .path()
        .join("models/test/another-checkpoint")
        .join("b".repeat(40))
        .join("complete.json");
    fs::write(&manifest, "bad manifest").unwrap();
    let failed = fixture.run("pull").await;
    assert!(!failed.status.success());
    let original = fixture.cached_snapshot();
    assert!(original.join("model.safetensors").exists());
    assert_eq!(fixture.catalog().await[0]["recipe_version"], old);
    let next = fixture.up("lfm3").await;
    assert!(next.status.success(), "{next:?}");
    assert!(String::from_utf8_lossy(&next.stderr).contains("updates the model weights"));
    assert_eq!(fixture.catalog().await[0]["recipe_version"], old);
    fs::remove_file(&manifest).unwrap();
    let pull = fixture.run("pull").await;
    assert!(pull.status.success(), "{pull:?}");
    assert!(manifest.exists());
    assert_eq!(
        fixture.catalog().await[0]["source"],
        "test/another-checkpoint"
    );
    let runtime = fixture.runtime();
    assert!(original.exists(), "the original worker is still serving");
    assert!(fixture.run("down").await.status.success());
    assert!(!original.exists());
    assert!(runtime.is_dir() && manifest.exists());
    fixture.finish().await;
}

#[tokio::test]
async fn pull_reclaims_only_replaced_unshared_weights_and_keeps_recipe_history() {
    let fixture = Fixture::new().await;
    let home = fixture.home.path();
    let original = fixture.cached_snapshot();
    let models = home.join("cookbooks/models");
    fixture.alias("shared");
    fixture.add_small_recipe();
    for name in ["lfm3", "shared"] {
        let result = fixture
            .server_command("pull")
            .arg(name)
            .output()
            .await
            .unwrap();
        assert!(result.status.success(), "{result:?}");
    }
    let old = bundle(CHILD, ENGINE)["version"].as_str().unwrap()[7..].to_string();
    let recipes = fs::read_dir(home.join("recipes"))
        .unwrap()
        .next()
        .unwrap()
        .unwrap()
        .path();
    let old_pair = recipes.join(format!("lfm3/lfm3~{old}.json"));
    let prior = fs::read(&old_pair).unwrap();
    let unrelated = home.join("models/test/unrelated");
    Fixture::seed_snapshot(&unrelated);
    for name in ["lfm3", "shared"] {
        fs::copy(
            models.join("small/small.toml"),
            models.join(format!("{name}/{name}.toml")),
        )
        .unwrap();
        let result = fixture
            .server_command("pull")
            .arg(name)
            .output()
            .await
            .unwrap();
        assert!(result.status.success(), "{result:?}");
        assert_eq!(original.exists(), name == "lfm3");
        assert!(
            home.join("models/test/another-checkpoint")
                .join("b".repeat(40))
                .join("complete.json")
                .exists()
        );
        assert_eq!(fs::read(&old_pair).unwrap(), prior);
        assert!(unrelated.join("model.safetensors").is_file());
    }
    fixture.finish().await;
}

#[tokio::test]
async fn runtime_update_waits_for_the_last_worker_and_installed_model() {
    for shared in [false, true] {
        let fixture = Fixture::new().await;
        assert!(fixture.up("lfm3").await.status.success());
        let runtime = fixture.runtime();
        let home = fixture.home.path();
        // Only the engine cookbook changed. The installed pair still describes
        // the previous exact release until a successful pull.
        let parent = home.join("cookbooks/engines/vllm-metal.toml");
        fs::write(&parent, ENGINE.replace("0.34.0", "0.35.0")).unwrap();
        let check = fixture.up("lfm3").await;
        assert!(check.status.success(), "{check:?}");
        let notice = String::from_utf8_lossy(&check.stderr);
        assert!(
            notice.contains("vllm-metal from 0.34.0 to 0.35.0")
                && notice.contains("cook pull lfm3"),
            "{notice}"
        );
        assert_eq!(fixture.catalog().await[0]["engine_version"], "0.34.0");
        let pull = fixture.run("pull").await;
        assert!(pull.status.success(), "{pull:?}");
        let catalog = fixture.catalog().await;
        assert_eq!(catalog[0]["engine_version"], "0.35.0");
        let next = home
            .join("runtimes")
            .join(catalog[0]["runtime_key"].as_str().unwrap());
        assert_ne!(runtime, next);
        assert!(runtime.is_dir() && !next.exists());
        if shared {
            // A different, stopped model can adopt the old runtime before shutdown.
            fixture.alias("shared");
            let mut pinned: toml::Value = toml::from_str(CHILD).unwrap();
            let original: toml::Value = toml::from_str(ENGINE).unwrap();
            pinned["runtime"] = original["tool"]["cook"]["runtime"].clone();
            fs::write(
                home.join("cookbooks/models/shared/shared.toml"),
                toml::to_string(&pinned).unwrap(),
            )
            .unwrap();
            let alias = fixture
                .server_command("pull")
                .arg("shared")
                .output()
                .await
                .unwrap();
            assert!(alias.status.success(), "{alias:?}");
        }
        assert!(fixture.run("down").await.status.success());
        assert_eq!(runtime.exists(), shared);
        if shared {
            assert!(fixture.remove("shared").await.status.success());
            assert!(!runtime.exists());
        }
        assert!(fixture.cached_snapshot().join("model.safetensors").exists());
        assert!(fixture.up("lfm3").await.status.success());
        assert_eq!(fixture.runtime(), next);
        fixture.finish().await;
    }
}

#[tokio::test]
async fn cleanup_preserves_another_registry_default_and_skips_unexpected_files() {
    let fixture = Fixture::new().await;
    let home = fixture.home.path();
    let second = catalog::start(home).unwrap();
    let pull = |base: &str| {
        let mut cmd = fixture.client("pull");
        cmd.args(["lfm3", "--url", base, "--insecure"]);
        async move {
            let result = cmd.output().await.unwrap();
            assert!(result.status.success(), "{result:?}");
        }
    };
    let original = fixture.cached_snapshot();
    assert!(fixture.up("lfm3").await.status.success());
    let runtime = fixture.runtime();
    assert!(fixture.run("down").await.status.success());
    pull(&second).await;
    fixture.add_small_recipe();
    let models = home.join("cookbooks/models");
    fs::copy(
        models.join("small/small.toml"),
        models.join("lfm3/lfm3.toml"),
    )
    .unwrap();
    fs::write(
        home.join("cookbooks/engines/vllm-metal.toml"),
        ENGINE.replace("2.14.0", "2.14.1"),
    )
    .unwrap();
    pull(&fixture.registry).await;
    assert!(original.join("model.safetensors").exists());
    assert!(runtime.is_dir());
    // Even after the last reference goes away, never recursively delete a
    // directory with a file that does not belong to the managed snapshot.
    let note = original.join("personal-notes.txt");
    fs::write(&note, "keep").unwrap();
    pull(&second).await;
    assert!(!runtime.exists());
    assert_eq!(fs::read_to_string(note).unwrap(), "keep");
    assert!(original.join("model.safetensors").exists());
    assert_eq!(
        fixture.catalog().await[0]["source"],
        "test/another-checkpoint"
    );
    fixture.finish().await;
}

#[tokio::test]
async fn switching_workers_rechecks_for_models_that_adopted_the_old_snapshot() {
    for shared in [false, true] {
        let fixture = Fixture::new().await;
        assert!(fixture.up("lfm3").await.status.success());
        let original = fixture.cached_snapshot();
        let models = fixture.home.path().join("cookbooks/models");
        fixture.add_small_recipe();
        fs::copy(
            models.join("small/small.toml"),
            models.join("lfm3/lfm3.toml"),
        )
        .unwrap();
        assert!(fixture.run("pull").await.status.success());
        assert!(original.exists());
        if shared {
            fixture.alias("shared");
            let alias = fixture
                .server_command("pull")
                .arg("shared")
                .output()
                .await
                .unwrap();
            assert!(alias.status.success(), "{alias:?}");
        }
        let switched = fixture.up("lfm3").await;
        assert!(switched.status.success(), "{switched:?}");
        assert_eq!(original.exists(), shared);
        fixture.finish().await;
    }
}

async fn changing_registry(
    state: Arc<Mutex<(StatusCode, Value)>>,
) -> (String, tokio::task::JoinHandle<()>) {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let base = format!("http://{}", listener.local_addr().unwrap());
    let app = Router::new().route(
        "/api/v1/resolve",
        post(move || {
            let (status, body) = state.lock().unwrap().clone();
            async move {
                if body.is_null() {
                    std::future::pending::<()>().await;
                }
                (status, Json(body))
            }
        }),
    );
    let server = tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
    (base, server)
}

#[tokio::test]
async fn only_a_pull_adopts_a_different_default_with_identical_cookbook_bytes() {
    let fixture = Fixture::new().await;
    let reply = Arc::new(Mutex::new((StatusCode::OK, bundle(CHILD, ENGINE))));
    let (base, server) = changing_registry(reply.clone()).await;
    let run = |verb: &str| {
        let mut cmd = fixture.client(verb);
        cmd.args(["lfm3", "--url", &base, "--insecure"]);
        async move { cmd.output().await.unwrap() }
    };
    assert!(run("pull").await.status.success());
    reply.lock().unwrap().1["catalog_revision"] = json!("b".repeat(40));
    let same = run("run").await;
    assert!(same.status.success() && !String::from_utf8_lossy(&same.stderr).contains("cook pull"));
    reply.lock().unwrap().1["recipe"] = json!("lfm3-small");
    let changed = run("run").await;
    assert!(changed.status.success(), "{changed:?}");
    assert!(
        String::from_utf8_lossy(&changed.stderr)
            .contains("default recipe for lfm3 changed from lfm3 to lfm3-small")
    );
    assert_eq!(fixture.catalog().await[0]["recipe_id"], "lfm3");
    assert!(run("pull").await.status.success());
    assert_eq!(fixture.catalog().await[0]["recipe_id"], "lfm3-small");
    // A stalled resolver must not hold up a cached run for the full fetch timeout.
    reply.lock().unwrap().1 = Value::Null;
    let offline = timeout(Duration::from_secs(5), run("run")).await.unwrap();
    assert!(offline.status.success(), "{offline:?}");
    assert!(String::from_utf8_lossy(&offline.stderr).contains("cached recipe"));
    assert_eq!(fixture.catalog().await[0]["recipe_id"], "lfm3-small");
    server.abort();
    fixture.finish().await;
}

#[tokio::test]
async fn registry_can_supply_a_new_group_and_variant_without_a_cli_alias() {
    let fixture = Fixture::new().await;
    let mut reply = bundle(CHILD, ENGINE);
    reply["model"] = json!("new-family");
    reply["recipe"] = json!("new-family-small");
    for name in ["new-family", "new-family-small"] {
        let output = request(&fixture, "pull", name, 200, &reply.to_string()).await;
        assert!(output.status.success(), "{output:?}");
        let models = fixture.catalog().await;
        let record = models.iter().find(|r| r["name"] == name).unwrap();
        assert_eq!(record["recipe_id"], "new-family-small");
    }
    let wrong = request(
        &fixture,
        "pull",
        "new-family-large",
        200,
        &reply.to_string(),
    )
    .await;
    assert!(!wrong.status.success());
    assert!(
        String::from_utf8_lossy(&wrong.stderr).contains("recipe ID"),
        "{wrong:?}"
    );
    fixture.finish().await;
}

#[tokio::test]
async fn registry_and_file_can_load_different_versions_under_the_same_name() {
    let fixture = Fixture::new().await;
    let local = fixture.home.path().join("cookbooks/models/lfm3/lfm3.toml");
    let custom = bundle(
        &CHILD.replace("max-model-len = 8192", "max-model-len = 4096"),
        &format!("{ENGINE}\n# reviewed\n"),
    );
    let pin = format!("lfm3@{}", custom["version"].as_str().unwrap());
    for verb in ["pull", "up"] {
        let result = request(&fixture, verb, &pin, 200, &custom.to_string()).await;
        assert!(result.status.success(), "{result:?}");
        assert!(String::from_utf8_lossy(&result.stderr).contains("custom recipe source"));
        let record = &fixture.catalog().await[0];
        assert_eq!(record["recipe_version"], custom["version"]);
        assert_eq!(record["context_length"], 4096);
        assert_eq!(record["custom_source"], true);
        assert_eq!(fs::read_to_string(&local).unwrap(), CHILD);
    }
    assert!(fixture.run("down").await.status.success());
    let reload = fixture.client("up").arg(&local).output().await.unwrap();
    assert!(reload.status.success(), "{reload:?}");
    let local = &fixture.catalog().await[0];
    assert_eq!(local["context_length"], 8192);
    assert_eq!(local["custom_source"], true);
    assert_ne!(local["recipe_version"], custom["version"]);
    fixture.finish().await;
}

#[tokio::test]
async fn invalid_custom_responses_never_fall_back_to_a_bundled_recipe() {
    let fixture = Fixture::empty().await;
    let valid = bundle(CHILD, ENGINE);
    let mut wrong_id = valid.clone();
    wrong_id["recipe"] = json!("qwen3");
    let mut changed = valid.clone();
    changed["cookbook"]["model"]["toml"] = json!(format!("{CHILD}\n"));
    let mut wrong_version = valid.clone();
    wrong_version["version"] = json!("sha256:invalid");
    let mut wrong_engine = valid.clone();
    wrong_engine["engine_version"] = json!("latest");
    let unsafe_parent = bundle(
        CHILD,
        &format!("{ENGINE}\n[unapproved]\ncommand='unknown'\n"),
    );
    for (status, name, body, expected) in [
        (
            422,
            "lfm3",
            json!({"code":"incompatible","reason":"Requires Apple M3"}).to_string(),
            "Requires Apple M3",
        ),
        (302, "lfm3", String::new(), "302"),
        (404, "lfm3", String::new(), "404"),
        (200, "lfm3", " ".repeat(16 * 1024 + 1), "exceeds"),
        (200, "lfm3", wrong_id.to_string(), "recipe ID"),
        (200, "lfm3", changed.to_string(), "TOML hash"),
        (200, "lfm3", wrong_version.to_string(), "recipe version"),
        (200, "lfm3", wrong_engine.to_string(), "engine version"),
        (
            200,
            "lfm3@000000000000",
            valid.to_string(),
            "version mismatch",
        ),
        (200, "lfm3", unsafe_parent.to_string(), "protected"),
    ] {
        let result = request(&fixture, "pull", name, status, &body).await;
        assert!(!result.status.success(), "{result:?}");
        assert!(
            String::from_utf8_lossy(&result.stderr).contains(expected),
            "{result:?}"
        );
    }
    assert!(!fixture.home.path().join("models").exists());
    assert!(fixture.catalog().await.is_empty());
    fixture.finish().await;
}

#[tokio::test]
async fn pin_survives_an_update_and_outage_but_not_an_explicit_refusal() {
    let fixture = Fixture::new().await;
    let old = bundle(CHILD, ENGINE);
    let new = bundle(&format!("{CHILD}\n# updated\n"), ENGINE);
    let pin = format!("lfm3@{}", &old["version"].as_str().unwrap()[7..19]);
    let reply = Arc::new(Mutex::new((StatusCode::OK, old.clone())));
    let (base, server) = changing_registry(reply.clone()).await;
    let run = |verb: &str, model: &str| {
        let mut cmd = fixture.client(verb);
        cmd.args([model, "--url", &base, "--insecure"]);
        async move { cmd.output().await.unwrap() }
    };
    assert!(run("pull", "lfm3").await.status.success());
    assert_eq!(fixture.catalog().await[0]["recipe_version"], old["version"]);
    *reply.lock().unwrap() = (StatusCode::OK, new.clone());
    assert!(run("pull", "lfm3").await.status.success());
    assert_eq!(fixture.catalog().await[0]["recipe_version"], new["version"]);
    // A cached download and an active worker must not bypass a new decision.
    assert!(run("up", "lfm3").await.status.success());
    *reply.lock().unwrap() = (
        StatusCode::UNPROCESSABLE_ENTITY,
        json!({"reason":"No longer compatible"}),
    );
    for verb in ["pull", "up"] {
        let refused = run(verb, "lfm3").await;
        assert!(!refused.status.success());
        assert!(String::from_utf8_lossy(&refused.stderr).contains("No longer compatible"));
    }
    assert!(fixture.run("down").await.status.success());
    *reply.lock().unwrap() = (StatusCode::OK, new.clone());
    // The server cannot replace a pin with the current default.
    assert!(!run("pull", &pin).await.status.success());
    *reply.lock().unwrap() = (
        StatusCode::UNPROCESSABLE_ENTITY,
        json!({"reason":"Refused pin"}),
    );
    let refused = run("up", &pin).await;
    assert!(!refused.status.success());
    assert!(String::from_utf8_lossy(&refused.stderr).contains("Refused pin"));
    *reply.lock().unwrap() = (StatusCode::SERVICE_UNAVAILABLE, json!({}));
    assert!(run("pull", &pin).await.status.success());
    assert_eq!(fixture.catalog().await[0]["recipe_version"], old["version"]);
    server.abort();
    let _ = server.await;
    let offline = run("up", &pin).await;
    assert!(offline.status.success(), "{offline:?}");
    assert!(String::from_utf8_lossy(&offline.stderr).contains("cached recipe"));
    assert!(fixture.run("down").await.status.success());
    assert!(run("pull", "lfm3").await.status.success());
    assert_eq!(fixture.catalog().await[0]["recipe_version"], new["version"]);
    assert!(!run("pull", "lfm3@000000000000").await.status.success());
    fixture.finish().await;
}
