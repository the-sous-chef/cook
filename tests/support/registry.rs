use super::*;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use tokio::io::{AsyncBufReadExt, AsyncReadExt};

fn bundle(child: &str, engine: &str) -> Value {
    let model_hash = Sha256::digest(child);
    let engine_hash = Sha256::digest(engine);
    let digest = Sha256::new()
        .chain_update(model_hash)
        .chain_update(engine_hash)
        .finalize();
    json!({
        "model": "lfm3",
        "recipe": "lfm3",
        "catalog_revision": "a".repeat(40),
        "version": format!("sha256:{digest:x}"),
        "cookbook": {
            "model": {"sha256": format!("{model_hash:x}"), "toml":child},
            "engine": {"sha256": format!("{engine_hash:x}"), "toml":engine}
        }
    })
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
async fn custom_recipe_reaches_the_worker_but_never_overwrites_an_override() {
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
    assert!(fixture.run("pull").await.status.success());
    let local = &fixture.catalog().await[0];
    assert_eq!(local["context_length"], 8192);
    assert_eq!(local["custom_source"], false);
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
        (
            200,
            "lfm3@000000000000",
            valid.to_string(),
            "version mismatch",
        ),
        (200, "lfm3", unsafe_parent.to_string(), "server"),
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
    use axum::{Json, Router, http::StatusCode, routing::post};
    use std::sync::{Arc, Mutex};

    let fixture = Fixture::new().await;
    let old = bundle(CHILD, ENGINE);
    let new = bundle(&format!("{CHILD}\n# updated\n"), ENGINE);
    let pin = format!("lfm3@{}", &old["version"].as_str().unwrap()[7..19]);
    let reply = Arc::new(Mutex::new((StatusCode::OK, old.clone())));
    let state = reply.clone();
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let base = format!("http://{}", listener.local_addr().unwrap());
    let app = Router::new().route(
        "/api/v1/resolve",
        post(move || {
            let (status, body) = state.lock().unwrap().clone();
            async move { (status, Json(body)) }
        }),
    );
    let server = tokio::spawn(async move {
        axum::serve(listener, app).await.unwrap();
    });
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
