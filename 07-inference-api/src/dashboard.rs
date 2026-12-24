mod engine;
mod gpu;
pub(crate) mod scorecard;
mod view;

use crate::App;
use axum::{Extension, Json, extract::State, response::Html};
use serde_json::{Value, json};
use std::{path::Path, sync::atomic::Ordering};

pub async fn page() -> Html<&'static str> {
    Html(include_str!("dashboard.html"))
}

#[derive(Clone, Default)]
pub struct Runtime {
    engine: Option<engine::Engine>,
    monitor: Option<gpu::Monitor>,
    scorecard: scorecard::Hub,
}

impl Runtime {
    pub fn for_db(db_path: &Path) -> Self {
        let scorecard = scorecard::Hub::open_db(db_path, None)
            .inspect_err(|err| eprintln!("Scorecard persistence unavailable: {err}"))
            .unwrap_or_default();
        Self {
            engine: None,
            monitor: None,
            scorecard,
        }
    }

    pub fn for_worker(worker: &Path, devices: usize) -> Self {
        Self::for_worker_with_db(worker, devices, None)
    }

    pub fn for_worker_with_db(worker: &Path, devices: usize, db_path: Option<&Path>) -> Self {
        let engine = engine::Engine::identify(worker)
            .inspect_err(|err| eprintln!("Worker identity unavailable: {err}"))
            .ok();
        let engine_sha = engine.as_ref().map(|item| item.sha256().to_owned());
        let scorecard = match db_path {
            Some(path) => scorecard::Hub::open_db(path, engine_sha)
                .inspect_err(|err| eprintln!("Scorecard persistence unavailable: {err}"))
                .unwrap_or_default(),
            None => scorecard::Hub::default(),
        };
        Self {
            engine,
            monitor: Some(gpu::Monitor::new(devices)),
            scorecard,
        }
    }

    pub(crate) fn scorecard(&self) -> &scorecard::Hub {
        &self.scorecard
    }
}

pub async fn data(
    State(app): State<App>,
    axum::extract::Query(query): axum::extract::Query<view::PageQuery>,
    Extension(runtime): Extension<Runtime>,
) -> Json<Value> {
    let gpus = match runtime.monitor {
        Some(monitor) => monitor.readings().await,
        None => Vec::new(),
    };
    let ready = app.queue.ready.load(Ordering::Relaxed);
    let stats = app.queue.stats();
    let queue = app.queue.snapshot();
    let history = app.queue.history();
    let (overview, history) = view::build(
        ready,
        app.adapter.context_limit(),
        &stats,
        &queue,
        &history,
        &gpus,
        query,
    );
    Json(json!({
        "model": app.model,
        "engine": runtime.engine,
        "ready": ready,
        "stats": stats,
        "queue": queue,
        "history": history,
        "anchors": app.queue.comparison(),
        "gpu": gpus.first(),
        "gpus": gpus,
        "view": overview
    }))
}
