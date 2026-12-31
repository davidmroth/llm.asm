mod assets;
mod gpu;
#[cfg(test)]
mod http_tests;
mod revalidate;
mod scorecard;
mod telemetry;
mod view;

use assets::AssetStore;
use axum::{
    Json, Router,
    extract::{Query, State},
    http::{HeaderMap, HeaderValue, StatusCode, header},
    response::{IntoResponse, Redirect, Response},
    routing::{get, post},
};
use gpu::Monitor;
use scorecard::Hub;
use serde_json::{Value, json};
use std::{env, net::SocketAddr, path::PathBuf, sync::Arc};
use telemetry::Telemetry;
use tower_http::compression::CompressionLayer;
use view::{PageQuery, scoped};

#[derive(Clone)]
pub(crate) struct Dashboard {
    upstream: String,
    api_key: Option<String>,
    assets: Arc<AssetStore>,
    gpu: Option<Monitor>,
    pub(crate) scorecard: Hub,
    client: reqwest::Client,
}

#[tokio::main]
async fn main() -> std::io::Result<()> {
    let bind = env::var("BIND_ADDR").unwrap_or_else(|_| "127.0.0.1".into());
    let port = env::var("PORT")
        .ok()
        .and_then(|value| value.parse().ok())
        .unwrap_or(8081);
    let dashboard = Dashboard::from_env();
    dashboard.remember_engine().await;
    let addr: SocketAddr = format!("{bind}:{port}")
        .parse()
        .map_err(|err| std::io::Error::other(format!("invalid bind address: {err}")))?;
    let listener = tokio::net::TcpListener::bind(addr).await?;
    eprintln!(
        "dashboard at http://{} upstream {}",
        listener.local_addr()?,
        dashboard.upstream
    );
    axum::serve(listener, routes(dashboard)).await
}

impl Dashboard {
    #[cfg(test)]
    fn for_tests(upstream: String, asset_dir: PathBuf, db: &std::path::Path) -> Self {
        Self {
            upstream,
            api_key: None,
            assets: Arc::new(AssetStore::new(asset_dir)),
            gpu: None,
            scorecard: Hub::open_db(db, None).unwrap_or_default(),
            client: reqwest::Client::new(),
        }
    }

    fn from_env() -> Self {
        let package_root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("..");
        let asset_dir = env::var_os("ASSET_DIR")
            .map(PathBuf::from)
            .unwrap_or_else(|| package_root.join("public"));
        let db = env::var_os("DASHBOARD_DB")
            .map(PathBuf::from)
            .unwrap_or_else(|| PathBuf::from("dashboard.sqlite"));
        let gpu_count = env::var("GPU_COUNT")
            .ok()
            .and_then(|value| value.parse().ok())
            .unwrap_or(2);
        Self {
            upstream: env::var("UPSTREAM")
                .unwrap_or_else(|_| "http://127.0.0.1:8080".into())
                .trim_end_matches('/')
                .to_owned(),
            api_key: api_key(),
            assets: Arc::new(AssetStore::new(asset_dir)),
            gpu: (gpu_count > 0).then(|| Monitor::new(gpu_count)),
            scorecard: Hub::open_db(&db, None).unwrap_or_default(),
            client: reqwest::Client::new(),
        }
    }

    async fn remember_engine(&self) {
        if let Ok(telemetry) = load_telemetry(self).await {
            let sha = telemetry
                .engine
                .as_ref()
                .and_then(|engine| engine.get("sha256"))
                .and_then(Value::as_str)
                .map(str::to_owned);
            self.scorecard.remember_engine_sha(sha);
        }
    }
}

fn api_key() -> Option<String> {
    if let Ok(key) = env::var("API_KEY")
        && !key.is_empty()
    {
        return Some(key);
    }
    let path = env::var_os("API_KEY_FILE")?;
    std::fs::read_to_string(path)
        .ok()
        .map(|value| value.trim().to_owned())
        .filter(|value| !value.is_empty())
}

fn routes(app: Dashboard) -> Router {
    Router::new()
        .route("/", get(|| async { Redirect::permanent("/dashboard") }))
        .route("/dashboard", get(page_dashboard))
        .route("/dashboard/", get(page_dashboard))
        .route("/dashboard/requests", get(page_dashboard))
        .route("/dashboard/model", get(page_model))
        .route("/dashboard/scorecard", get(page_scorecard))
        .route("/dashboard/metrics", get(metrics))
        .route("/dashboard/data", get(data))
        .route("/dashboard/model/data", get(model_data))
        .route("/dashboard/expert-cache/data", get(expert_cache_data))
        .route("/dashboard/decode-timing/data", timing_route("/decode-timing"))
        .route("/dashboard/prefill-timing/data", timing_route("/prefill-timing"))
        .route("/dashboard/vision-timing/data", timing_route("/vision-timing"))
        .route("/dashboard/model/decode-timing.js", asset_route("model/decode-timing.js"))
        .route("/dashboard/model/prefill-timing.js", asset_route("model/prefill-timing.js"))
        .route("/dashboard/model/vision-timing.js", asset_route("model/vision-timing.js"))
        .route("/dashboard/model/timing-view.js", asset_route("model/timing-view.js"))
        .route("/dashboard/model/tabs.js", asset_route("model/tabs.js"))
        .route("/dashboard/dashboard.css", get(asset_dashboard_css))
        .route(
            "/dashboard/loading.js",
            get(|State(app): State<Dashboard>| async move { serve_asset(&app, "loading.js") }),
        )
        .route("/dashboard/nav.css", get(asset_nav_css))
        .route("/dashboard/nav.js", get(asset_nav_js))
        .route("/dashboard/scorecard.css", get(asset_scorecard_css))
        .route("/dashboard/scorecard.js", get(asset_scorecard_js))
        .route("/dashboard/model/view.js", get(asset_model_js))
        .route("/dashboard/model/view.css", get(asset_model_css))
        .route("/dashboard/scorecard/data", get(scorecard::data))
        .route("/dashboard/scorecard/runs", get(scorecard::runs))
        .route(
            "/dashboard/scorecard/runs/{run_id}",
            get(scorecard::run_by_id),
        )
        .route("/dashboard/scorecard/suites", get(scorecard::suites))
        .route("/dashboard/scorecard/tests", get(scorecard::tests))
        .route("/dashboard/scorecard/launch", post(scorecard::launch_suite))
        .route("/dashboard/scorecard/events", post(scorecard::ingest))
        .route("/dashboard/scorecard/ws", get(scorecard::ws))
        .route("/metrics", get(metrics))
        .route("/health", get(health))
        .route("/ready", get(ready))
        .route("/favicon.svg", get(asset_favicon))
        .route("/favicon.ico", get(|| async { Redirect::temporary("/favicon.svg") }))
        .route("/requests", get(|| async { Redirect::permanent("/dashboard/requests") }))
        .route("/model", get(|| async { Redirect::permanent("/dashboard/model") }))
        .route("/nav.css", get(|| async { Redirect::permanent("/dashboard/nav.css") }))
        .route("/nav.js", get(|| async { Redirect::permanent("/dashboard/nav.js") }))
        .layer(CompressionLayer::new())
        .with_state(app)
}

async fn page_dashboard(State(app): State<Dashboard>) -> Response {
    serve_asset(&app, "dashboard.html")
}

async fn page_model(State(app): State<Dashboard>) -> Response {
    serve_asset(&app, "model.html")
}

async fn page_scorecard(State(app): State<Dashboard>) -> Response {
    serve_asset(&app, "scorecard.html")
}

async fn asset_dashboard_css(State(app): State<Dashboard>) -> Response {
    serve_asset(&app, "dashboard.css")
}

async fn asset_nav_css(State(app): State<Dashboard>) -> Response {
    serve_asset(&app, "nav.css")
}

async fn asset_nav_js(State(app): State<Dashboard>) -> Response {
    serve_asset(&app, "nav.js")
}

async fn asset_scorecard_css(State(app): State<Dashboard>) -> Response {
    serve_asset(&app, "scorecard.css")
}

async fn asset_scorecard_js(State(app): State<Dashboard>) -> Response {
    serve_asset(&app, "scorecard.js")
}

async fn asset_model_js(State(app): State<Dashboard>) -> Response {
    serve_asset(&app, "model/view.js")
}

async fn asset_model_css(State(app): State<Dashboard>) -> Response {
    serve_asset(&app, "model/view.css")
}

async fn asset_favicon(State(app): State<Dashboard>) -> Response {
    serve_asset(&app, "favicon.svg")
}

fn serve_asset(app: &Dashboard, name: &str) -> Response {
    match app.assets.read(name) {
        Ok((bytes, content_type)) => (
            [
                (header::CONTENT_TYPE, HeaderValue::from_static(content_type)),
                (header::CACHE_CONTROL, HeaderValue::from_static("no-store")),
            ],
            bytes,
        )
            .into_response(),
        Err(_) => StatusCode::NOT_FOUND.into_response(),
    }
}

async fn data(
    State(app): State<Dashboard>,
    Query(query): Query<PageQuery>,
    Query(pairs): Query<Vec<(String, String)>>,
    headers: HeaderMap,
) -> Response {
    let expansion = match scoped::Expansion::from_pairs(pairs) {
        Ok(expansion) => expansion,
        Err(err) => return (StatusCode::BAD_REQUEST, err.to_string()).into_response(),
    };
    let scope = query.scope();
    let (telemetry, gpus) = tokio::join!(load_telemetry(&app), read_gpus(&app, scope));
    let telemetry = match telemetry {
        Ok(telemetry) => telemetry,
        Err(message) => return unavailable(message),
    };
    if scope == scoped::Scope::Full {
        return full_snapshot(telemetry, &gpus, query);
    }
    revalidate::json_response(
        &headers,
        &scoped::build(&telemetry, &gpus, &query, &expansion),
    )
}

async fn read_gpus(app: &Dashboard, scope: scoped::Scope) -> Vec<Value> {
    match &app.gpu {
        Some(monitor) if scope.needs_gpu() => monitor.readings().await,
        _ => Vec::new(),
    }
}

fn full_snapshot(telemetry: Telemetry, gpus: &[Value], query: PageQuery) -> Response {
    let (overview, history) = view::build(
        telemetry.ready,
        telemetry.context_limit,
        &telemetry.stats,
        &telemetry.queue,
        &telemetry.history,
        gpus,
        query,
    );
    Json(json!({
        "model": telemetry.model,
        "engine": telemetry.engine,
        "ready": telemetry.ready,
        "stats": telemetry.stats,
        "queue": telemetry.queue,
        "history": history,
        "anchors": telemetry.anchors,
        "gpu": gpus.first(),
        "gpus": gpus,
        "view": overview
    }))
    .into_response()
}

async fn model_data(State(app): State<Dashboard>) -> Response {
    match load_telemetry(&app).await {
        Ok(telemetry) => (
            [(header::CACHE_CONTROL, "no-store")],
            Json(telemetry.moe.unwrap_or(Value::Null)),
        )
            .into_response(),
        Err(message) => unavailable(message),
    }
}

async fn expert_cache_data(State(app): State<Dashboard>) -> Response {
    relay_json(&app, "/expert-cache").await
}

/// Forwards filters unchanged; the API validates them and does the math.
fn timing_route(endpoint: &'static str) -> axum::routing::MethodRouter<Dashboard> {
    get(
        move |State(app): State<Dashboard>,
              axum::extract::RawQuery(query): axum::extract::RawQuery| async move {
            match query {
                Some(query) => relay_json(&app, &format!("{endpoint}?{query}")).await,
                None => relay_json(&app, endpoint).await,
            }
        },
    )
}

fn asset_route(name: &'static str) -> axum::routing::MethodRouter<Dashboard> {
    get(move |State(app): State<Dashboard>| async move { serve_asset(&app, name) })
}

async fn relay_json(app: &Dashboard, path: &str) -> Response {
    match fetch_json(app, path).await {
        Ok(payload) => ([(header::CACHE_CONTROL, "no-store")], Json(payload)).into_response(),
        Err(message) => unavailable(message),
    }
}

async fn metrics(State(app): State<Dashboard>) -> Response {
    match fetch_text(&app, "/metrics").await {
        Ok(body) => ([(header::CONTENT_TYPE, "text/plain; charset=utf-8")], body).into_response(),
        Err(message) => unavailable(message),
    }
}

async fn health(State(app): State<Dashboard>) -> Response {
    match fetch_text(&app, "/health").await {
        Ok(_) => StatusCode::OK.into_response(),
        Err(message) => unavailable(message),
    }
}

async fn ready(State(app): State<Dashboard>) -> Response {
    match load_telemetry(&app).await {
        Ok(telemetry) if telemetry.ready => StatusCode::OK.into_response(),
        Ok(_) => StatusCode::SERVICE_UNAVAILABLE.into_response(),
        Err(message) => unavailable(message),
    }
}

async fn load_telemetry(app: &Dashboard) -> Result<Telemetry, String> {
    telemetry::fetch(&app.client, &app.upstream, app.api_key.as_deref()).await
}

async fn fetch_json(app: &Dashboard, path: &str) -> Result<Value, String> {
    let mut request = app.client.get(format!("{}{path}", app.upstream));
    if let Some(key) = &app.api_key {
        request = request.header("authorization", format!("Bearer {key}"));
    }
    let response = request
        .send()
        .await
        .map_err(|err| format!("upstream unavailable: {err}"))?;
    if !response.status().is_success() {
        return Err(format!("upstream status {}", response.status()));
    }
    response
        .json()
        .await
        .map_err(|err| format!("upstream payload: {err}"))
}

async fn fetch_text(app: &Dashboard, path: &str) -> Result<String, String> {
    let mut request = app.client.get(format!("{}{path}", app.upstream));
    if let Some(key) = &app.api_key {
        request = request.header("authorization", format!("Bearer {key}"));
    }
    let response = request
        .send()
        .await
        .map_err(|err| format!("upstream unavailable: {err}"))?;
    if !response.status().is_success() && path != "/ready" {
        return Err(format!("upstream status {}", response.status()));
    }
    response
        .text()
        .await
        .map_err(|err| format!("upstream payload: {err}"))
}

fn unavailable(message: String) -> Response {
    (
        StatusCode::BAD_GATEWAY,
        [(header::CONTENT_TYPE, "text/plain; charset=utf-8")],
        message,
    )
        .into_response()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn asset_store_rejects_parent_paths() {
        let store = AssetStore::new(PathBuf::from("/tmp"));
        assert!(store.read("../secret").is_err());
    }
}
