//! Live scorecard board: ingest events, keep a snapshot, and fan them out.

use axum::{
    Json,
    extract::ws::{Message, WebSocket, WebSocketUpgrade},
    http::StatusCode,
    response::{Html, IntoResponse},
};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::{
    env, fs,
    path::PathBuf,
    sync::{Arc, Mutex},
};
use tokio::sync::broadcast;

const EVENT_KINDS: [&str; 4] = [
    "suite_started",
    "test_started",
    "test_finished",
    "suite_finished",
];
const TEST_STATUSES: [&str; 4] = ["running", "passed", "failed", "skipped"];

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct ScoreEvent {
    pub suite_id: String,
    pub run_id: String,
    pub kind: String,
    #[serde(default)]
    pub test_id: Option<String>,
    #[serde(default)]
    pub name: Option<String>,
    #[serde(default)]
    pub status: Option<String>,
    #[serde(default)]
    pub reason: Option<String>,
    #[serde(default)]
    pub elapsed_ms: Option<u64>,
    #[serde(default)]
    pub details: Value,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct TestRow {
    pub test_id: String,
    pub name: String,
    pub status: String,
    pub reason: Option<String>,
    pub elapsed_ms: Option<u64>,
    #[serde(default)]
    pub details: Value,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct Snapshot {
    pub suite_id: Option<String>,
    pub run_id: Option<String>,
    pub status: String,
    pub passed: usize,
    pub failed: usize,
    pub running: usize,
    pub tests: Vec<TestRow>,
}

impl Default for Snapshot {
    fn default() -> Self {
        Self {
            suite_id: None,
            run_id: None,
            status: "idle".into(),
            passed: 0,
            failed: 0,
            running: 0,
            tests: Vec::new(),
        }
    }
}

#[derive(Clone)]
pub struct Hub {
    inner: Arc<Mutex<Board>>,
    tx: broadcast::Sender<ScoreEvent>,
    persist_path: Option<PathBuf>,
}

struct Board {
    snapshot: Snapshot,
}

impl Default for Hub {
    fn default() -> Self {
        Self::open(env::var_os("ASM_SCORECARD_PATH").map(PathBuf::from))
    }
}

impl Hub {
    pub fn open(persist_path: Option<PathBuf>) -> Self {
        let snapshot = persist_path
            .as_ref()
            .and_then(|path| fs::read_to_string(path).ok())
            .and_then(|text| serde_json::from_str(&text).ok())
            .unwrap_or_default();
        let (tx, _) = broadcast::channel(256);
        Self {
            inner: Arc::new(Mutex::new(Board { snapshot })),
            tx,
            persist_path,
        }
    }

    pub fn snapshot(&self) -> Snapshot {
        self.inner.lock().expect("scorecard lock").snapshot.clone()
    }

    pub fn ingest(&self, event: ScoreEvent) -> Result<Snapshot, String> {
        validate_event(&event)?;
        let snapshot = {
            let mut board = self.inner.lock().expect("scorecard lock");
            board.snapshot = apply_event(&board.snapshot, &event);
            board.snapshot.clone()
        };
        self.persist(&snapshot);
        let _ = self.tx.send(event);
        Ok(snapshot)
    }

    fn persist(&self, snapshot: &Snapshot) {
        let Some(path) = &self.persist_path else {
            return;
        };
        if let Some(parent) = path.parent() {
            let _ = fs::create_dir_all(parent);
        }
        if let Ok(text) = serde_json::to_string_pretty(snapshot) {
            let _ = fs::write(path, text);
        }
    }

    async fn serve(self, mut socket: WebSocket) {
        let snapshot = self.snapshot();
        if socket
            .send(Message::Text(snapshot_message(&snapshot).into()))
            .await
            .is_err()
        {
            return;
        }
        let mut rx = self.tx.subscribe();
        loop {
            tokio::select! {
                incoming = socket.recv() => {
                    match incoming {
                        Some(Ok(Message::Close(_))) | None => break,
                        Some(Ok(_)) => {}
                        Some(Err(_)) => break,
                    }
                }
                event = rx.recv() => {
                    match event {
                        Ok(event) => {
                            let payload = json!({"type":"event","event": event, "snapshot": self.snapshot()});
                            if socket.send(Message::Text(payload.to_string().into())).await.is_err() {
                                break;
                            }
                        }
                        Err(broadcast::error::RecvError::Lagged(_)) => {
                            let snapshot = self.snapshot();
                            if socket.send(Message::Text(snapshot_message(&snapshot).into())).await.is_err() {
                                break;
                            }
                        }
                        Err(broadcast::error::RecvError::Closed) => break,
                    }
                }
            }
        }
    }
}

pub fn validate_event(event: &ScoreEvent) -> Result<(), String> {
    if event.suite_id.trim().is_empty() || event.run_id.trim().is_empty() {
        return Err("scorecard events need suite_id and run_id".into());
    }
    if !EVENT_KINDS.contains(&event.kind.as_str()) {
        return Err(format!("unknown scorecard event kind: {}", event.kind));
    }
    if matches!(event.kind.as_str(), "test_started" | "test_finished")
        && event.test_id.as_deref().unwrap_or("").is_empty()
    {
        return Err(format!("{} needs a test_id", event.kind));
    }
    if let Some(status) = &event.status
        && !TEST_STATUSES.contains(&status.as_str())
    {
        return Err(format!("unknown scorecard status: {status}"));
    }
    Ok(())
}

pub fn apply_event(snapshot: &Snapshot, event: &ScoreEvent) -> Snapshot {
    let mut board = if event.kind == "suite_started"
        || snapshot
            .run_id
            .as_ref()
            .is_some_and(|run_id| run_id != &event.run_id)
    {
        Snapshot {
            suite_id: Some(event.suite_id.clone()),
            run_id: Some(event.run_id.clone()),
            status: "running".into(),
            ..Snapshot::default()
        }
    } else {
        snapshot.clone()
    };
    board.suite_id = Some(event.suite_id.clone());
    board.run_id = Some(event.run_id.clone());
    match event.kind.as_str() {
        "suite_started" => board.status = "running".into(),
        "test_started" => {
            upsert_test(&mut board, event, "running");
            board.status = "running".into();
        }
        "test_finished" => {
            upsert_test(&mut board, event, event.status.as_deref().unwrap_or("failed"));
        }
        "suite_finished" => {
            board.status = event.status.clone().unwrap_or_else(|| {
                if board.tests.iter().any(|row| row.status == "failed") {
                    "failed".into()
                } else {
                    "passed".into()
                }
            });
        }
        _ => {}
    }
    recount(&mut board);
    board
}

fn upsert_test(board: &mut Snapshot, event: &ScoreEvent, status: &str) {
    let test_id = event.test_id.clone().unwrap_or_default();
    let row = TestRow {
        name: event.name.clone().unwrap_or_else(|| test_id.clone()),
        test_id: test_id.clone(),
        status: status.into(),
        reason: event.reason.clone(),
        elapsed_ms: event.elapsed_ms,
        details: event.details.clone(),
    };
    if let Some(existing) = board.tests.iter_mut().find(|item| item.test_id == test_id) {
        if row.name != test_id {
            existing.name = row.name;
        }
        existing.status = row.status;
        if row.reason.is_some() {
            existing.reason = row.reason;
        }
        if row.elapsed_ms.is_some() {
            existing.elapsed_ms = row.elapsed_ms;
        }
        if !row.details.is_null() {
            existing.details = row.details;
        }
        return;
    }
    board.tests.push(row);
}

fn recount(board: &mut Snapshot) {
    board.passed = board.tests.iter().filter(|row| row.status == "passed").count();
    board.failed = board.tests.iter().filter(|row| row.status == "failed").count();
    board.running = board.tests.iter().filter(|row| row.status == "running").count();
}

fn snapshot_message(snapshot: &Snapshot) -> String {
    json!({"type":"snapshot","snapshot": snapshot}).to_string()
}

pub async fn page() -> Html<&'static str> {
    Html(include_str!("scorecard.html"))
}

pub async fn data(axum::Extension(runtime): axum::Extension<super::Runtime>) -> Json<Snapshot> {
    Json(runtime.scorecard().snapshot())
}

pub async fn ingest(
    axum::Extension(runtime): axum::Extension<super::Runtime>,
    Json(event): Json<ScoreEvent>,
) -> Result<Json<Snapshot>, (StatusCode, String)> {
    runtime
        .scorecard()
        .ingest(event)
        .map(Json)
        .map_err(|reason| (StatusCode::BAD_REQUEST, reason))
}

pub async fn ws(
    upgrade: WebSocketUpgrade,
    axum::Extension(runtime): axum::Extension<super::Runtime>,
) -> impl IntoResponse {
    let hub = runtime.scorecard().clone();
    upgrade.on_upgrade(move |socket| hub.serve(socket))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn finished(test_id: &str, status: &str, reason: Option<&str>) -> ScoreEvent {
        ScoreEvent {
            suite_id: "fast".into(),
            run_id: "run-1".into(),
            kind: "test_finished".into(),
            test_id: Some(test_id.into()),
            name: Some(test_id.into()),
            status: Some(status.into()),
            reason: reason.map(str::to_string),
            elapsed_ms: Some(12),
            details: Value::Null,
        }
    }

    #[test]
    fn failed_row_keeps_the_reason() {
        let started = ScoreEvent {
            suite_id: "fast".into(),
            run_id: "run-1".into(),
            kind: "suite_started".into(),
            test_id: None,
            name: None,
            status: None,
            reason: None,
            elapsed_ms: None,
            details: Value::Null,
        };
        let snapshot = apply_event(&Snapshot::default(), &started);
        let snapshot = apply_event(
            &snapshot,
            &finished("quick-mixed", "failed", Some("whitespace_indent_mismatch")),
        );
        assert_eq!(snapshot.failed, 1);
        assert_eq!(
            snapshot.tests[0].reason.as_deref(),
            Some("whitespace_indent_mismatch")
        );
    }

    #[test]
    fn rejects_a_finished_event_without_a_test_id() {
        let event = ScoreEvent {
            suite_id: "fast".into(),
            run_id: "run-1".into(),
            kind: "test_finished".into(),
            test_id: None,
            name: None,
            status: Some("failed".into()),
            reason: None,
            elapsed_ms: None,
            details: Value::Null,
        };
        assert!(validate_event(&event).is_err());
    }
}
