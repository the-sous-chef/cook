use std::{
    path::Path,
    pin::Pin,
    task::{Context, Poll},
    time::Duration,
};

use anyhow::Result;
use axum::{
    Router,
    body::{Body, to_bytes},
    extract::{Request, State},
    http::{HeaderMap, Method, StatusCode, header},
    response::{IntoResponse, Response},
};
use sha2::{Digest, Sha256};
use subtle::ConstantTimeEq;
use tokio::{sync::watch, time::timeout};

use crate::{
    history::History,
    lifetime::{Activity, Lifetime, TTL_HEADER},
};

const MAX_REQUEST_BYTES: usize = 16 * 1024 * 1024;

#[derive(Clone)]
pub(crate) struct Gateway {
    key_hash: [u8; 32],
    backend: watch::Receiver<Option<Backend>>,
    history: History,
    lifetime: Lifetime,
}

#[derive(Clone)]
pub(crate) struct Backend {
    client: reqwest::Client,
    engine_key: String,
    model: String,
}

impl Backend {
    pub fn new(socket: &Path, engine_key: String, model: &str) -> Result<Self> {
        let client = reqwest::Client::builder()
            .unix_socket(socket)
            .no_proxy()
            .redirect(reqwest::redirect::Policy::none())
            .connect_timeout(Duration::from_secs(2))
            .build()?;
        Ok(Self {
            client,
            engine_key,
            model: model.into(),
        })
    }

    pub async fn healthy(&self) -> bool {
        timeout(
            Duration::from_secs(2),
            self.client.get("http://engine/health").send(),
        )
        .await
        .is_ok_and(|result| result.is_ok_and(|response| response.status().is_success()))
    }
}

impl Gateway {
    pub fn new(
        key: &str,
        backend: watch::Receiver<Option<Backend>>,
        history: History,
        lifetime: Lifetime,
    ) -> Self {
        Self {
            key_hash: Sha256::digest(key.as_bytes()).into(),
            backend,
            history,
            lifetime,
        }
    }

    pub fn router(self) -> Router {
        Router::new().fallback(forward).with_state(self)
    }

    fn authorized(&self, headers: &HeaderMap) -> bool {
        let mut found = false;
        for name in ["authorization", "x-api-key"] {
            let values: Vec<_> = headers.get_all(name).iter().collect();
            if values.is_empty() {
                continue;
            }
            if values.len() != 1 {
                return false;
            }
            let Ok(value) = values[0].to_str() else {
                return false;
            };
            let token = if name == "authorization" {
                let Some((scheme, token)) = value.split_once(' ') else {
                    return false;
                };
                if !scheme.eq_ignore_ascii_case("bearer") {
                    return false;
                }
                token
            } else {
                value
            };
            let digest: [u8; 32] = Sha256::digest(token.as_bytes()).into();
            if !bool::from(digest.ct_eq(&self.key_hash)) {
                return false;
            }
            found = true;
        }
        found
    }
}

fn allowed(method: &Method, path: &str) -> bool {
    match *method {
        Method::GET => {
            matches!(path, "/health" | "/models" | "/v1/models")
                || path
                    .strip_prefix("/v1/models/")
                    .is_some_and(|name| !name.is_empty())
        }
        Method::POST => matches!(
            path,
            "/v1/chat/completions"
                | "/v1/completions"
                | "/v1/responses"
                | "/v1/messages"
                | "/v1/messages/count_tokens"
        ),
        _ => false,
    }
}

async fn forward(State(gateway): State<Gateway>, request: Request) -> Response {
    let anthropic = request.uri().path().starts_with("/v1/messages");
    if request.headers().contains_key(header::ORIGIN) {
        return error(
            StatusCode::FORBIDDEN,
            "Browser origins are not allowed",
            anthropic,
        );
    }
    if !allowed(request.method(), request.uri().path()) {
        return error(StatusCode::NOT_FOUND, "Unknown endpoint", anthropic);
    }
    if !gateway.authorized(request.headers()) {
        return error(StatusCode::UNAUTHORIZED, "Invalid API key", anthropic);
    }
    if request.uri().path() == "/health" {
        return axum::Json(serde_json::json!({"status":"ok"})).into_response();
    }
    let backend = gateway.backend.borrow().clone();
    if request.uri().path() == "/models" {
        let loaded = backend.as_ref().map(|backend| backend.model.as_str());
        return axum::Json(gateway.history.details(loaded)).into_response();
    }
    if request.uri().path() == "/v1/models" {
        return axum::Json(gateway.history.openai_models()).into_response();
    }
    if let Some(name) = request.uri().path().strip_prefix("/v1/models/") {
        return match gateway.history.openai_model(name) {
            Some(model) => axum::Json(model).into_response(),
            None => error(StatusCode::NOT_FOUND, "Unknown model", false),
        };
    }
    let mut ttl_headers = request.headers().get_all(TTL_HEADER).iter();
    let ttl = match ttl_headers.next() {
        Some(value) => match value.to_str().ok().and_then(|value| value.parse().ok()) {
            Some(ttl) if ttl_headers.next().is_none() => Some(ttl),
            _ => {
                return error(
                    StatusCode::BAD_REQUEST,
                    "X-Cook-TTL must be whole seconds or use s, m, or h (such as 30s or 5m); use 0 to disable",
                    anthropic,
                );
            }
        },
        None => None,
    };
    let Some(activity) = gateway.lifetime.begin(ttl) else {
        return error(
            StatusCode::SERVICE_UNAVAILABLE,
            "Cook is shutting down",
            anthropic,
        );
    };
    let Some(backend) = backend else {
        return error(
            StatusCode::SERVICE_UNAVAILABLE,
            "No model is running; use cook up <model>",
            anthropic,
        );
    };
    // Build the target from an exact allowed path, never a client-supplied host.
    let (parts, body) = request.into_parts();
    let mut url = format!("http://engine{}", parts.uri.path());
    if let Some(query) = parts.uri.query() {
        url.push('?');
        url.push_str(query);
    }
    let bytes = match timeout(Duration::from_secs(30), to_bytes(body, MAX_REQUEST_BYTES)).await {
        Ok(Ok(bytes)) => bytes,
        Ok(Err(_)) => {
            return error(
                StatusCode::PAYLOAD_TOO_LARGE,
                "Request body is too large or invalid",
                anthropic,
            );
        }
        Err(_) => {
            return error(
                StatusCode::REQUEST_TIMEOUT,
                "Request body timed out",
                anthropic,
            );
        }
    };
    let mut headers = parts.headers;
    clean_headers(&mut headers);
    let response = match backend
        .client
        .request(parts.method, url)
        .headers(headers)
        // Client credentials never reach the engine. Only Cook knows this key.
        .bearer_auth(&backend.engine_key)
        .body(bytes)
        .send()
        .await
    {
        Ok(response) => response,
        Err(_) => {
            return error(
                StatusCode::BAD_GATEWAY,
                "Inference server is unavailable",
                anthropic,
            );
        }
    };
    let status = response.status();
    if status.is_success()
        && let Err(error) = gateway.history.used(&backend.model)
    {
        eprintln!("Cannot record model use: {error:#}");
    }
    let mut headers = response.headers().clone();
    clean_headers(&mut headers);
    // Preserve SSE chunks, error bodies, and status codes without JSON conversion.
    let mut output = Response::new(Body::new(ActiveBody {
        body: Body::from_stream(response.bytes_stream()),
        activity: Some(activity),
    }));
    *output.status_mut() = status;
    *output.headers_mut() = headers;
    output
}

struct ActiveBody {
    body: Body,
    activity: Option<Activity>,
}

impl http_body::Body for ActiveBody {
    type Data = axum::body::Bytes;
    type Error = axum::Error;

    fn poll_frame(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
    ) -> Poll<Option<Result<http_body::Frame<Self::Data>, Self::Error>>> {
        let result = Pin::new(&mut self.body).poll_frame(cx);
        if matches!(result, Poll::Ready(None | Some(Err(_)))) {
            self.activity.take();
        }
        result
    }

    fn is_end_stream(&self) -> bool {
        self.body.is_end_stream()
    }

    fn size_hint(&self) -> http_body::SizeHint {
        self.body.size_hint()
    }
}

fn clean_headers(headers: &mut HeaderMap) {
    let nominated: Vec<String> = headers
        .get_all(header::CONNECTION)
        .iter()
        .filter_map(|value| value.to_str().ok())
        .flat_map(|value| value.split(','))
        .map(|name| name.trim().to_owned())
        .collect();
    for name in nominated {
        headers.remove(name);
    }
    for name in [
        "connection",
        "keep-alive",
        "proxy-authenticate",
        "proxy-authorization",
        "te",
        "trailer",
        "transfer-encoding",
        "upgrade",
        "host",
        "content-length",
        "authorization",
        "x-api-key",
        TTL_HEADER,
        "cookie",
        "set-cookie",
        "forwarded",
        "x-forwarded-for",
        "x-forwarded-host",
        "x-forwarded-proto",
        "access-control-allow-origin",
        "access-control-allow-credentials",
    ] {
        headers.remove(name);
    }
}

fn error(status: StatusCode, message: &str, anthropic: bool) -> Response {
    let kind = match status {
        StatusCode::UNAUTHORIZED => "authentication_error",
        StatusCode::FORBIDDEN => "permission_error",
        StatusCode::NOT_FOUND => "not_found_error",
        StatusCode::BAD_GATEWAY | StatusCode::SERVICE_UNAVAILABLE => "api_error",
        _ => "invalid_request_error",
    };
    let body = if anthropic {
        serde_json::json!({"type":"error", "error":{"type":kind, "message":message}})
    } else {
        serde_json::json!({"error":{"type":kind, "message":message, "param":null, "code":null}})
    };
    (status, axum::Json(body)).into_response()
}
