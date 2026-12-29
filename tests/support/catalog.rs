//! Serve the test recipes over the public resolver protocol, without a live deployment.
use std::{fs, net::TcpListener, path::Path};

use axum::{Json, Router, http::StatusCode, routing::post};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

pub fn bundle(model: &str, recipe: &str, child: &str, engine: &str) -> Value {
    let model_hash = Sha256::digest(child);
    let engine_hash = Sha256::digest(engine);
    let digest = Sha256::new()
        .chain_update(model_hash)
        .chain_update(engine_hash)
        .finalize();
    json!({
        "model": model,
        "recipe": recipe,
        "catalog_revision": "a".repeat(40),
        "version": format!("sha256:{digest:x}"),
        "cookbook": {
            "model": {"sha256": format!("{model_hash:x}"), "toml":child},
            "engine": {"sha256": format!("{engine_hash:x}"), "toml":engine}
        }
    })
}

fn lookup(home: &Path, name: &str) -> Option<Value> {
    if name.is_empty()
        || !name
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b"-_".contains(&b))
    {
        return None;
    }
    let checkout = Path::new(env!("CARGO_MANIFEST_DIR")).join("cookbooks");
    let fixture = home.join("cookbooks");
    let (model, recipe) = match name {
        "qwen4" => ("qwen4", "qwen4-splash"),
        variant if variant.starts_with("qwen4-") => ("qwen4", variant),
        _ => (name, name),
    };
    let read = |path: &str| {
        fs::read_to_string(fixture.join(path))
            .or_else(|_| fs::read_to_string(checkout.join(path)))
            .ok()
    };
    let child = read(&format!("models/{model}/{recipe}.toml"))?;
    let parsed: toml::Value = toml::from_str(&child).ok()?;
    let parent = parsed.get("extends")?.as_str()?;
    if Path::new(parent).file_name()?.to_str()? != parent {
        return None;
    }
    let engine = read(&format!("engines/{parent}"))?;
    Some(bundle(model, recipe, &child, &engine))
}

// The test runtime shuts down the server when the test finishes.
pub fn start(home: &Path) -> std::io::Result<String> {
    let home = home.to_path_buf();
    let listener = TcpListener::bind("127.0.0.1:0")?;
    let url = format!("http://{}", listener.local_addr()?);
    listener.set_nonblocking(true)?;
    let listener = tokio::net::TcpListener::from_std(listener)?;
    let app = Router::new().route(
        "/api/v1/resolve",
        post(move |Json(request): Json<Value>| {
            let response = request["model"]
                .as_str()
                .and_then(|name| lookup(&home, name));
            async move {
                response.map(Json).ok_or((
                    StatusCode::UNPROCESSABLE_ENTITY,
                    Json(json!({"reason":"Unknown model"})),
                ))
            }
        }),
    );
    tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
    Ok(url)
}
