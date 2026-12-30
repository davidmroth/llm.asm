//! Inference facts published by the API for the dashboard.

use serde::Deserialize;
use serde_json::Value;
use std::{collections::VecDeque, time::Duration};

/// Shorter than the browser's own limit, so a stuck API is reported as such.
const FETCH_TIMEOUT: Duration = Duration::from_secs(10);

#[derive(Clone, Debug, Deserialize)]
pub struct Telemetry {
    pub model: String,
    pub ready: bool,
    pub context_limit: Option<u32>,
    pub engine: Option<Value>,
    pub stats: Value,
    pub queue: Value,
    pub history: VecDeque<Value>,
    pub anchors: Option<Value>,
    pub moe: Option<Value>,
}

pub async fn fetch(
    client: &reqwest::Client,
    upstream: &str,
    api_key: Option<&str>,
) -> Result<Telemetry, String> {
    let mut request = client
        .get(format!("{upstream}/telemetry"))
        .timeout(FETCH_TIMEOUT);
    if let Some(key) = api_key {
        request = request.header("authorization", format!("Bearer {key}"));
    }
    let response = request
        .send()
        .await
        .map_err(|err| format!("telemetry unavailable: {err}"))?;
    if !response.status().is_success() {
        return Err(format!("telemetry status {}", response.status()));
    }
    response
        .json()
        .await
        .map_err(|err| format!("telemetry payload: {err}"))
}
