use std::{
    collections::VecDeque,
    path::{Path, PathBuf},
    pin::Pin,
    sync::{Arc, Mutex},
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
use tokio::{sync::oneshot, time::timeout};
use tokio_util::sync::CancellationToken;

use crate::{
    ModelName, controller,
    history::{self, ModelState},
    lifetime::{Activity, TTL_HEADER},
    logs::{self, Event},
};

const MAX_REQUEST_BYTES: usize = 16 * 1024 * 1024;

#[derive(Clone)]
pub(crate) struct Gateway {
    home: PathBuf,
    controller: Arc<controller::State>,
}

/// Only ready engines are routable. The front is the least recently used.
#[derive(Default)]
pub(crate) struct Servers {
    pub startup: tokio::sync::Mutex<()>,
    ready: Mutex<VecDeque<Server>>,
}

struct Server {
    ready_at: u64,
    version: String,
    backend: Arc<Backend>,
    cancel: CancellationToken,
    stopped: oneshot::Receiver<()>,
}

impl Server {
    fn busy(&self) -> bool {
        Arc::strong_count(&self.backend) > 1
    }
}

impl Servers {
    pub fn publish(
        &self,
        backend: Backend,
        version: &str,
        cancel: &CancellationToken,
    ) -> oneshot::Sender<()> {
        let (done, stopped) = oneshot::channel();
        self.ready.lock().unwrap().push_back(Server {
            ready_at: history::now(),
            version: version.to_owned(),
            backend: Arc::new(backend),
            cancel: cancel.clone(),
            stopped,
        });
        done
    }

    pub fn unpublish(&self, name: &ModelName) {
        self.ready
            .lock()
            .unwrap()
            .retain(|s| &s.backend.model != name);
    }

    // Only the registry and in-flight requests own references. Select and
    // remove under the same lock used to acquire a request's reference.
    pub async fn evict_idle(&self, target: Option<&ModelName>) -> Option<ModelName> {
        let server = {
            let mut ready = self.ready.lock().unwrap();
            let index = ready.iter().position(|s| {
                target.is_none_or(|name| name == &s.backend.model)
                    && !s.cancel.is_cancelled()
                    && !s.busy()
            })?;
            let server = ready.remove(index)?;
            server.cancel.cancel();
            server
        };
        let _ = server.stopped.await;
        Some(server.backend.model.clone())
    }

    fn acquire(&self, name: Option<&str>) -> Result<Arc<Backend>, (StatusCode, &'static str)> {
        let mut ready = self.ready.lock().unwrap();
        if ready.is_empty() {
            return Err((
                StatusCode::SERVICE_UNAVAILABLE,
                "No model is running; use cook up <model>",
            ));
        }
        let index = match name {
            Some(name) => ready
                .iter()
                .position(|s| s.backend.model.as_str() == name)
                .ok_or((StatusCode::NOT_FOUND, "Requested model is not running"))?,
            None if ready.len() == 1 => 0,
            None => {
                return Err((
                    StatusCode::BAD_REQUEST,
                    "Specify a model when multiple models are running",
                ));
            }
        };
        let server = ready.remove(index).unwrap();
        let backend = server.backend.clone();
        ready.push_back(server);
        Ok(backend)
    }

    pub fn touch(&self, name: &ModelName) -> bool {
        self.acquire(Some(name.as_str())).is_ok()
    }
}

pub(crate) struct Backend {
    client: reqwest::Client,
    engine_key: String,
    model: ModelName,
    engine: &'static str,
    readiness_path: &'static str,
}

impl Backend {
    pub fn new(
        socket: &Path,
        engine_key: String,
        model: ModelName,
        engine: &'static str,
        readiness_path: &'static str,
    ) -> Result<Self> {
        let client = reqwest::Client::builder()
            .unix_socket(socket)
            .no_proxy()
            .redirect(reqwest::redirect::Policy::none())
            .connect_timeout(Duration::from_secs(2))
            .build()?;
        Ok(Self {
            client,
            engine_key,
            model,
            engine,
            readiness_path,
        })
    }

    pub async fn healthy(&self) -> bool {
        timeout(
            Duration::from_secs(2),
            self.client
                .get(format!("http://engine{}", self.readiness_path))
                .send(),
        )
        .await
        .is_ok_and(|result| result.is_ok_and(|response| response.status().is_success()))
    }
}

impl Gateway {
    pub fn new(home: PathBuf, controller: Arc<controller::State>) -> Self {
        Self { home, controller }
    }

    fn log_failure(&self, backend: &Backend, code: &'static str, status: Option<StatusCode>) {
        // A request that outlives its model must not recreate a removed log.
        let active = self.controller.servers.ready.lock().unwrap();
        if active
            .iter()
            .any(|s| s.backend.engine_key == backend.engine_key)
        {
            let mut event =
                Event::error("inference", code).for_model(&backend.model, backend.engine);
            event.http_status = status.map(|s| s.as_u16());
            event.record(&self.home);
        }
    }

    pub fn router(self) -> Router {
        Router::new().fallback(forward).with_state(self)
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
    let controller = &gateway.controller;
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
    if request.uri().path() == "/health" {
        return axum::Json(serde_json::json!({"status":"ok"})).into_response();
    }
    if request.uri().path() == "/models" {
        let starting = controller.starting().await;
        let ready = controller.servers.ready.lock().unwrap();
        // A model can become ready between snapshots. Prefer its ready state.
        let live = ready
            .iter()
            .map(|server| {
                (
                    server.backend.model.as_str(),
                    ModelState::Ready {
                        since: server.ready_at,
                        busy: server.busy(),
                        version: &server.version,
                    },
                )
            })
            .chain(
                starting
                    .iter()
                    .map(|name| (name.as_str(), ModelState::Starting)),
            );
        return axum::Json(controller.history.details(live)).into_response();
    }
    if request.uri().path() == "/v1/models" {
        return axum::Json(controller.history.openai_models()).into_response();
    }
    if let Some(name) = request.uri().path().strip_prefix("/v1/models/") {
        return match controller.history.openai_model(name) {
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
    let Some(activity) = controller.lifetime.begin(ttl) else {
        return error(
            StatusCode::SERVICE_UNAVAILABLE,
            "Cook is shutting down",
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
    // Inspect just the routing field. Forward the original bytes unchanged.
    #[derive(serde::Deserialize)]
    struct Routing {
        model: String,
    }
    let routing = serde_json::from_slice::<Routing>(&bytes).ok();
    let backend = match controller
        .servers
        .acquire(routing.as_ref().map(|r| r.model.as_str()))
    {
        Ok(backend) => backend,
        Err((code, message)) => return error(code, message, anthropic),
    };
    let mut headers = parts.headers;
    clean_headers(&mut headers);
    let response = match backend
        .client
        .request(parts.method, url)
        .headers(headers)
        // Replace any client credentials with the engine's per-launch token.
        .bearer_auth(&backend.engine_key)
        .body(bytes)
        .send()
        .await
    {
        Ok(response) => response,
        Err(_) => {
            gateway.log_failure(
                &backend,
                "engine_unavailable",
                Some(StatusCode::BAD_GATEWAY),
            );
            return error(
                StatusCode::BAD_GATEWAY,
                "Inference server is unavailable",
                anthropic,
            );
        }
    };
    let status = response.status();
    if status.is_server_error() {
        gateway.log_failure(&backend, "inference_failed", Some(status));
    }
    if status.is_success()
        && let Err(error) = controller.history.used(backend.model.as_str())
    {
        gateway.log_failure(&backend, "catalog_update_failed", None);
        logs::server(format_args!("Cannot record model use: {error:#}"));
    }
    let mut headers = response.headers().clone();
    clean_headers(&mut headers);
    // Preserve SSE chunks, error bodies, and status codes without JSON conversion.
    let mut output = Response::new(Body::new(ActiveBody {
        body: Body::from_stream(response.bytes_stream()),
        activity: Some((activity, backend)),
    }));
    *output.status_mut() = status;
    *output.headers_mut() = headers;
    output
}

struct ActiveBody {
    body: Body,
    // Pin the engine until the last response frame, including SSE streams.
    activity: Option<(Activity, Arc<Backend>)>,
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
