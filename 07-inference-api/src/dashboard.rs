mod view;

use crate::App;
use axum::{Json, extract::State, response::Html};
use serde_json::{Value, json};
use std::{env, io, sync::atomic::Ordering, time::Duration};
use tokio::{
    process::Command,
    sync::Mutex,
    time::{Instant, timeout},
};

pub async fn page() -> Html<&'static str> {
    Html(include_str!("dashboard.html"))
}

async fn sample() -> io::Result<Value> {
    let device = env::var("CUDA_VISIBLE_DEVICES").unwrap_or_else(|_| "0".into());
    let output=timeout(Duration::from_secs(2),Command::new("nvidia-smi")
        .env_remove("API_KEY")
        .args(["-i",device.split(',').next().unwrap(),
        "--query-gpu=name,utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw,power.limit",
        "--format=csv,noheader,nounits"])
        .kill_on_drop(true).output()).await??;
    if !output.status.success() {
        return Err(io::Error::other("nvidia-smi failed"));
    }
    let line = String::from_utf8_lossy(&output.stdout);
    let fields: Vec<_> = line.trim().split(',').map(str::trim).collect();
    let [name, load, used, total, temp, power, power_limit] = fields.as_slice() else {
        return Err(io::Error::other("unexpected GPU sample"));
    };
    let number = |s: &str| s.parse::<f64>().ok();
    Ok(json!({
        "name": name,
        "load": number(load),
        "used": number(used),
        "total": number(total),
        "temp": number(temp),
        "power": number(power),
        "power_limit": number(power_limit)
    }))
}

async fn gpu() -> Value {
    static LAST: Mutex<Option<(Instant, Value)>> = Mutex::const_new(None);
    let mut last = LAST.lock().await;
    if let Some((at, value)) = &*last
        && at.elapsed() < Duration::from_secs(2)
    {
        return value.clone();
    }
    let value = sample()
        .await
        .unwrap_or_else(|err| json!({"error":err.to_string()}));
    *last = Some((Instant::now(), value.clone()));
    value
}

pub async fn data(
    State(app): State<App>,
    axum::extract::Query(query): axum::extract::Query<view::PageQuery>,
) -> Json<Value> {
    let gpu = if app.model == "mock" {
        Value::Null
    } else {
        gpu().await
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
        &gpu,
        query,
    );
    Json(json!({
        "model": app.model,
        "ready": ready,
        "stats": stats,
        "queue": queue,
        "history": history,
        "anchors": app.queue.comparison(),
        "gpu": gpu,
        "view": overview
    }))
}
