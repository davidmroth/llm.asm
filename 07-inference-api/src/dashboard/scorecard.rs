//! Live scorecard board: ingest events, persist run history in SQLite, and fan out updates.

mod catalog;
mod store;

use axum::{
    Json,
    extract::{
        Path,
        ws::{Message, WebSocket, WebSocketUpgrade},
    },
    http::StatusCode,
    response::{Html, IntoResponse},
};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::{
    path::Path as FsPath,
    sync::{Arc, Mutex},
    time::{SystemTime, UNIX_EPOCH},
};
use store::Store;
use tokio::sync::broadcast;

const EVENT_KINDS: [&str; 4] = [
    "suite_started",
    "test_started",
    "test_finished",
    "suite_finished",
];
const TEST_STATUSES: [&str; 5] = ["running", "passed", "failed", "known_miss", "skipped"];
const HISTORY_LIMIT: usize = 100;

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct ScoreEvent {
    pub suite_id: String,
    pub run_id: String,
    pub kind: String,
    #[serde(default)]
    pub label: Option<String>,
    #[serde(default)]
    pub unique_id: Option<String>,
    #[serde(default)]
    pub test_id: Option<String>,
    #[serde(default)]
    pub name: Option<String>,
    #[serde(default)]
    pub description: Option<String>,
    #[serde(default)]
    pub group: Option<String>,
    #[serde(default)]
    pub status: Option<String>,
    #[serde(default)]
    pub reason: Option<String>,
    #[serde(default)]
    pub elapsed_ms: Option<u64>,
    #[serde(default)]
    pub expected_total: Option<usize>,
    #[serde(default)]
    pub details: Value,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct TestRow {
    pub test_id: String,
    pub name: String,
    #[serde(default)]
    pub description: Option<String>,
    #[serde(default)]
    pub group: Option<String>,
    #[serde(default)]
    pub group_name: Option<String>,
    pub status: String,
    pub reason: Option<String>,
    pub elapsed_ms: Option<u64>,
    #[serde(default)]
    pub started_at_ms: Option<u64>,
    #[serde(default)]
    pub finished_at_ms: Option<u64>,
    #[serde(default)]
    pub details: Value,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct Snapshot {
    pub suite_id: Option<String>,
    pub run_id: Option<String>,
    #[serde(default)]
    pub label: Option<String>,
    #[serde(default)]
    pub unique_id: Option<String>,
    #[serde(default)]
    pub suite_name: String,
    #[serde(default)]
    pub name: Option<String>,
    #[serde(default)]
    pub description: Option<String>,
    pub status: String,
    #[serde(default)]
    pub reason: Option<String>,
    pub passed: usize,
    pub failed: usize,
    #[serde(default)]
    pub known_failed: usize,
    pub running: usize,
    #[serde(default)]
    pub skipped: usize,
    #[serde(default)]
    pub total: usize,
    #[serde(default)]
    pub elapsed_ms: Option<u64>,
    #[serde(default)]
    pub started_at_ms: Option<u64>,
    #[serde(default)]
    pub updated_at_ms: Option<u64>,
    #[serde(default)]
    pub finished_at_ms: Option<u64>,
    #[serde(default)]
    pub engine_sha: Option<String>,
    pub tests: Vec<TestRow>,
}

impl Default for Snapshot {
    fn default() -> Self {
        Self {
            suite_id: None,
            run_id: None,
            label: None,
            unique_id: None,
            suite_name: String::new(),
            name: None,
            description: None,
            status: "idle".into(),
            reason: None,
            passed: 0,
            failed: 0,
            known_failed: 0,
            running: 0,
            skipped: 0,
            total: 0,
            elapsed_ms: None,
            started_at_ms: None,
            updated_at_ms: None,
            finished_at_ms: None,
            engine_sha: None,
            tests: Vec::new(),
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct RunSummary {
    pub run_id: String,
    pub suite_id: String,
    pub label: Option<String>,
    pub unique_id: Option<String>,
    pub suite_name: String,
    pub name: Option<String>,
    #[serde(default)]
    pub description: Option<String>,
    pub status: String,
    pub reason: Option<String>,
    pub passed: usize,
    pub failed: usize,
    pub known_failed: usize,
    pub running: usize,
    pub skipped: usize,
    pub total: usize,
    pub pass_rate_pct: Option<f64>,
    pub elapsed_ms: Option<u64>,
    pub started_at_ms: Option<u64>,
    pub finished_at_ms: Option<u64>,
    pub engine_sha: Option<String>,
}

#[derive(Clone, Debug, Serialize)]
pub struct BoardResponse {
    #[serde(flatten)]
    pub snapshot: Snapshot,
    pub runs: Vec<RunSummary>,
    pub previous: Option<RunSummary>,
}

#[derive(Clone, Debug, Serialize)]
pub struct RunDetailResponse {
    pub run: Snapshot,
    pub previous: Option<RunSummary>,
}

#[derive(Clone, Debug, Serialize)]
pub struct RunsResponse {
    pub runs: Vec<RunSummary>,
}

#[derive(Clone)]
pub struct Hub {
    inner: Arc<Mutex<Board>>,
    tx: broadcast::Sender<BroadcastFrame>,
    engine_sha: Option<String>,
}

struct Board {
    snapshot: Snapshot,
    store: Store,
}

#[derive(Clone)]
struct BroadcastFrame {
    event: ScoreEvent,
    snapshot: Snapshot,
    runs: Vec<RunSummary>,
}

impl Default for Hub {
    fn default() -> Self {
        let store = Store::in_memory().expect("in-memory scorecard store");
        Self::from_store(store, None)
    }
}

impl Hub {
    pub fn open_db(path: &FsPath, engine_sha: Option<String>) -> std::io::Result<Self> {
        let store = Store::open_file(path)?;
        Ok(Self::from_store(store, engine_sha))
    }

    fn from_store(store: Store, engine_sha: Option<String>) -> Self {
        let snapshot = store.load_latest().ok().flatten().unwrap_or_default();
        let (tx, _) = broadcast::channel(256);
        Self {
            inner: Arc::new(Mutex::new(Board { snapshot, store })),
            tx,
            engine_sha,
        }
    }

    #[cfg(test)]
    pub fn snapshot(&self) -> Snapshot {
        self.inner.lock().expect("scorecard lock").snapshot.clone()
    }

    pub fn board(&self) -> BoardResponse {
        let board = self.inner.lock().expect("scorecard lock");
        let mut snapshot = board.snapshot.clone();
        catalog::enrich_snapshot(&mut snapshot);
        let mut runs = board.store.list_runs(HISTORY_LIMIT).unwrap_or_default();
        for run in &mut runs {
            catalog::enrich_run(run);
        }
        let previous =
            find_previous_run(&runs, snapshot.run_id.as_deref(), snapshot.suite_id.as_deref());
        BoardResponse {
            snapshot,
            runs,
            previous,
        }
    }

    pub fn runs(&self) -> Vec<RunSummary> {
        let mut runs = self
            .inner
            .lock()
            .expect("scorecard lock")
            .store
            .list_runs(HISTORY_LIMIT)
            .unwrap_or_default();
        for run in &mut runs {
            catalog::enrich_run(run);
        }
        runs
    }

    pub fn run_detail(&self, run_id: &str) -> Option<RunDetailResponse> {
        let board = self.inner.lock().expect("scorecard lock");
        let mut run = board.store.load_run(run_id).ok().flatten()?;
        catalog::enrich_snapshot(&mut run);
        let mut runs = board.store.list_runs(HISTORY_LIMIT).unwrap_or_default();
        for item in &mut runs {
            catalog::enrich_run(item);
        }
        let previous = find_previous_run(&runs, run.run_id.as_deref(), run.suite_id.as_deref());
        Some(RunDetailResponse { run, previous })
    }

    pub fn ingest(&self, event: ScoreEvent) -> Result<Snapshot, String> {
        validate_event(&event)?;
        let now_ms = unix_now_ms();
        let (snapshot, runs) = {
            let mut board = self.inner.lock().expect("scorecard lock");
            let is_new_run = event.kind == "suite_started"
                || board.snapshot.run_id.as_deref() != Some(event.run_id.as_str());
            let base = if is_new_run {
                if event.kind == "suite_started" {
                    Snapshot::default()
                } else {
                    board
                        .store
                        .load_run(&event.run_id)
                        .ok()
                        .flatten()
                        .unwrap_or_default()
                }
            } else {
                board.snapshot.clone()
            };
            let mut next = apply_event_at(&base, &event, now_ms, self.engine_sha.as_deref());
            catalog::enrich_snapshot(&mut next);
            board
                .store
                .record(&event, &next, now_ms)
                .map_err(|err| format!("failed to persist scorecard event: {err}"))?;
            board.snapshot = next.clone();
            let mut runs = board.store.list_runs(HISTORY_LIMIT).unwrap_or_default();
            for run in &mut runs {
                catalog::enrich_run(run);
            }
            (next, runs)
        };
        let _ = self.tx.send(BroadcastFrame {
            event,
            snapshot: snapshot.clone(),
            runs,
        });
        Ok(snapshot)
    }

    async fn serve(self, mut socket: WebSocket) {
        let initial = self.board();
        if socket
            .send(Message::Text(snapshot_message(&initial).into()))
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
                frame = rx.recv() => {
                    match frame {
                        Ok(frame) => {
                            let previous = find_previous_run(
                                &frame.runs,
                                frame.snapshot.run_id.as_deref(),
                                frame.snapshot.suite_id.as_deref(),
                            );
                            let payload = json!({
                                "type": "event",
                                "event": frame.event,
                                "snapshot": frame.snapshot,
                                "runs": frame.runs,
                                "previous": previous,
                            });
                            if socket.send(Message::Text(payload.to_string().into())).await.is_err() {
                                break;
                            }
                        }
                        Err(broadcast::error::RecvError::Lagged(_)) => {
                            let board = self.board();
                            if socket.send(Message::Text(snapshot_message(&board).into())).await.is_err() {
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

pub fn format_suite_name(
    suite_id: &str,
    label: Option<&str>,
    unique_id: Option<&str>,
    run_id: &str,
) -> String {
    let _ = (label, unique_id, run_id);
    catalog::suite_title(suite_id.trim())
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

#[cfg(test)]
pub fn apply_event(snapshot: &Snapshot, event: &ScoreEvent) -> Snapshot {
    apply_event_at(snapshot, event, unix_now_ms(), None)
}

pub fn apply_event_at(
    snapshot: &Snapshot,
    event: &ScoreEvent,
    now_ms: u64,
    engine_sha: Option<&str>,
) -> Snapshot {
    let reset = event.kind == "suite_started"
        || snapshot
            .run_id
            .as_ref()
            .is_some_and(|run_id| run_id != &event.run_id);
    let mut board = if reset {
        Snapshot {
            suite_id: Some(event.suite_id.clone()),
            run_id: Some(event.run_id.clone()),
            label: clean_opt(event.label.as_deref()),
            unique_id: clean_opt(event.unique_id.as_deref()),
            name: event.name.clone(),
            status: "running".into(),
            started_at_ms: Some(now_ms),
            updated_at_ms: Some(now_ms),
            engine_sha: engine_sha.map(short_sha),
            total: event.expected_total.unwrap_or(0),
            ..Snapshot::default()
        }
    } else {
        snapshot.clone()
    };
    board.suite_id = Some(event.suite_id.clone());
    board.run_id = Some(event.run_id.clone());
    if let Some(label) = clean_opt(event.label.as_deref()) {
        board.label = Some(label);
    }
    if let Some(unique_id) = clean_opt(event.unique_id.as_deref()) {
        board.unique_id = Some(unique_id);
    }
    board.suite_name = format_suite_name(
        &event.suite_id,
        board.label.as_deref(),
        board.unique_id.as_deref(),
        &event.run_id,
    );
    board.updated_at_ms = Some(now_ms);
    if board.started_at_ms.is_none() {
        board.started_at_ms = Some(now_ms);
    }
    if board.engine_sha.is_none() {
        board.engine_sha = engine_sha.map(short_sha);
    }
    if let Some(expected) = event.expected_total
        && expected > board.total
    {
        board.total = expected;
    }

    match event.kind.as_str() {
        "suite_started" => {
            board.status = "running".into();
            board.name = event.name.clone().or(board.name);
            board.reason = event.reason.clone();
            board.finished_at_ms = None;
        }
        "test_started" => {
            upsert_test(&mut board, event, "running", now_ms);
            board.status = "running".into();
            board.finished_at_ms = None;
        }
        "test_finished" => {
            let status = normalize_test_status(event);
            upsert_test(&mut board, event, &status, now_ms);
        }
        "suite_finished" => {
            board.finished_at_ms = Some(now_ms);
            if let Some(reason) = &event.reason {
                board.reason = Some(reason.clone());
            }
            if let Some(elapsed) = event.elapsed_ms {
                board.elapsed_ms = Some(elapsed);
            } else if let Some(started) = board.started_at_ms {
                board.elapsed_ms = Some(now_ms.saturating_sub(started));
            }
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

fn clean_opt(value: Option<&str>) -> Option<String> {
    value
        .map(str::trim)
        .filter(|item| !item.is_empty())
        .map(str::to_string)
}

fn normalize_test_status(event: &ScoreEvent) -> String {
    let raw = event.status.as_deref().unwrap_or("failed");
    let known_miss = event
        .details
        .get("known_miss")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    if raw == "failed" && known_miss {
        return "known_miss".into();
    }
    raw.into()
}

fn upsert_test(board: &mut Snapshot, event: &ScoreEvent, status: &str, now_ms: u64) {
    let test_id = event.test_id.clone().unwrap_or_default();
    let incoming_name = catalog::test_title(&test_id, event.name.as_deref());
    let incoming_description = catalog::test_description(&test_id, event.description.as_deref());
    if let Some(existing) = board.tests.iter_mut().find(|item| item.test_id == test_id) {
        existing.name = incoming_name;
        if incoming_description.is_some() {
            existing.description = incoming_description;
        }
        if event.group.is_some() {
            existing.group = event.group.clone();
        }
        existing.status = status.into();
        if status == "running" {
            existing.started_at_ms = existing.started_at_ms.or(Some(now_ms));
            existing.finished_at_ms = None;
        } else {
            existing.finished_at_ms = Some(now_ms);
        }
        if event.reason.is_some() {
            existing.reason = event.reason.clone();
        }
        if event.elapsed_ms.is_some() {
            existing.elapsed_ms = event.elapsed_ms;
        }
        if !event.details.is_null() {
            existing.details = event.details.clone();
        }
        return;
    }
    board.tests.push(TestRow {
        name: incoming_name,
        description: incoming_description,
        test_id,
        group: event.group.clone(),
        group_name: event.group.as_deref().map(catalog::group_title),
        status: status.into(),
        reason: event.reason.clone(),
        elapsed_ms: event.elapsed_ms,
        started_at_ms: Some(now_ms),
        finished_at_ms: (status != "running").then_some(now_ms),
        details: event.details.clone(),
    });
}

fn recount(board: &mut Snapshot) {
    board.passed = board.tests.iter().filter(|row| row.status == "passed").count();
    board.failed = board.tests.iter().filter(|row| row.status == "failed").count();
    board.known_failed = board
        .tests
        .iter()
        .filter(|row| row.status == "known_miss")
        .count();
    board.running = board.tests.iter().filter(|row| row.status == "running").count();
    board.skipped = board.tests.iter().filter(|row| row.status == "skipped").count();
    board.total = board.total.max(board.tests.len());
}

pub(crate) fn compute_pass_rate(passed: usize, failed: usize, known_failed: usize) -> Option<f64> {
    let decided = passed + failed + known_failed;
    if decided == 0 {
        return None;
    }
    Some(((passed as f64 / decided as f64) * 1000.0).round() / 10.0)
}

fn find_previous_run(
    runs: &[RunSummary],
    current_run_id: Option<&str>,
    suite_id: Option<&str>,
) -> Option<RunSummary> {
    let current = current_run_id?;
    let current_idx = runs.iter().position(|item| item.run_id == current)?;
    let same_suite = runs[current_idx + 1..].iter().find(|item| {
        suite_id.is_none_or(|suite| item.suite_id == suite)
            && matches!(item.status.as_str(), "passed" | "failed")
    });
    same_suite
        .or_else(|| {
            runs[current_idx + 1..]
                .iter()
                .find(|item| matches!(item.status.as_str(), "passed" | "failed"))
        })
        .cloned()
}

fn short_sha(sha: &str) -> String {
    sha.chars().take(8).collect()
}

fn unix_now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|dur| dur.as_millis() as u64)
        .unwrap_or(0)
}

fn snapshot_message(board: &BoardResponse) -> String {
    json!({
        "type": "snapshot",
        "snapshot": board.snapshot,
        "runs": board.runs,
        "previous": board.previous,
    })
    .to_string()
}

pub async fn page() -> Html<&'static str> {
    Html(include_str!("scorecard.html"))
}

pub async fn data(
    axum::Extension(runtime): axum::Extension<super::Runtime>,
) -> Json<BoardResponse> {
    Json(runtime.scorecard().board())
}

pub async fn runs(
    axum::Extension(runtime): axum::Extension<super::Runtime>,
) -> Json<RunsResponse> {
    Json(RunsResponse {
        runs: runtime.scorecard().runs(),
    })
}

pub async fn run_by_id(
    Path(run_id): Path<String>,
    axum::Extension(runtime): axum::Extension<super::Runtime>,
) -> Result<Json<RunDetailResponse>, StatusCode> {
    runtime
        .scorecard()
        .run_detail(&run_id)
        .map(Json)
        .ok_or(StatusCode::NOT_FOUND)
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

    fn event(run_id: &str, kind: &str, test_id: Option<&str>, status: Option<&str>) -> ScoreEvent {
        ScoreEvent {
            suite_id: "fast-suite".into(),
            run_id: run_id.into(),
            kind: kind.into(),
            label: Some("baseline".into()),
            unique_id: Some(format!("id-{run_id}")),
            test_id: test_id.map(str::to_string),
            name: test_id.map(str::to_string),
            description: None,
            group: Some("quick-greedy".into()),
            status: status.map(str::to_string),
            reason: None,
            elapsed_ms: Some(120),
            expected_total: None,
            details: Value::Null,
        }
    }

    #[test]
    fn catalog_renames_the_crash_test() {
        assert_eq!(
            catalog::test_title(
                "exhausted_turn_budget_does_not_force_token_before_prefill",
                None
            ),
            "Spent thinking budget does not crash the next request"
        );
        assert!(
            catalog::test_description(
                "exhausted_turn_budget_does_not_force_token_before_prefill",
                None
            )
            .unwrap()
            .contains("thinking budget")
        );
    }

    #[test]
    fn formats_suite_name_from_parts() {
        assert_eq!(
            format_suite_name("fast-suite", Some("baseline"), Some("a8f31c"), "run-1"),
            "Fast suite"
        );
        assert_eq!(
            format_suite_name("fast-suite", None, None, "20261223T173030Z"),
            "Fast suite"
        );
    }

    #[test]
    fn failed_row_keeps_the_reason() {
        let started = event("run-1", "suite_started", None, None);
        let mut finish = event("run-1", "test_finished", Some("quick-mixed"), Some("failed"));
        finish.reason = Some("whitespace_indent_mismatch".into());
        let snapshot = apply_event(&Snapshot::default(), &started);
        let snapshot = apply_event(&snapshot, &finish);
        assert_eq!(snapshot.failed, 1);
        assert_eq!(snapshot.suite_name, "Fast suite");
        assert_eq!(
            snapshot.tests[0].reason.as_deref(),
            Some("whitespace_indent_mismatch")
        );
    }

    #[test]
    fn known_miss_is_counted_separately_from_regressions() {
        let mut finish = event("run-1", "test_finished", Some("quick-mixed"), Some("failed"));
        finish.details = json!({"known_miss": true});
        let snapshot = apply_event(&Snapshot::default(), &finish);
        assert_eq!(snapshot.failed, 0);
        assert_eq!(snapshot.known_failed, 1);
        assert_eq!(snapshot.tests[0].status, "known_miss");
    }

    #[test]
    fn rejects_a_finished_event_without_a_test_id() {
        let bad = event("run-1", "test_finished", None, Some("failed"));
        assert!(validate_event(&bad).is_err());
    }

    #[test]
    fn persists_runs_and_events_across_hub_reopen() {
        let dir = tempfile::tempdir().unwrap();
        let db = dir.path().join("dashboard.sqlite");
        {
            let hub = Hub::open_db(&db, Some("4791e3bd12345678".into())).unwrap();
            let mut start = event("run-1", "suite_started", None, None);
            start.expected_total = Some(2);
            hub.ingest(start).unwrap();
            hub.ingest(event("run-1", "test_finished", Some("t1"), Some("passed")))
                .unwrap();
            hub.ingest(event("run-1", "suite_finished", None, Some("passed")))
                .unwrap();
            let store = Store::open_file(&db).unwrap();
            assert_eq!(store.event_count("run-1").unwrap(), 3);
        }
        let reopened = Hub::open_db(&db, Some("4791e3bd12345678".into())).unwrap();
        let board = reopened.board();
        assert_eq!(board.snapshot.run_id.as_deref(), Some("run-1"));
        assert_eq!(board.snapshot.suite_name, "Fast suite");
        assert_eq!(board.snapshot.label.as_deref(), Some("baseline"));
        assert_eq!(board.snapshot.passed, 1);
        assert_eq!(board.snapshot.engine_sha.as_deref(), Some("4791e3bd"));
        assert_eq!(board.runs.len(), 1);
        assert_eq!(board.runs[0].suite_name, "Fast suite");
        assert_eq!(board.runs[0].pass_rate_pct, Some(100.0));
    }

    #[test]
    fn migrates_legacy_scorecard_runs_table_without_losing_rows() {
        let dir = tempfile::tempdir().unwrap();
        let db = dir.path().join("legacy.sqlite");
        {
            let conn = rusqlite::Connection::open(&db).unwrap();
            conn.execute_batch(
                "CREATE TABLE scorecard_runs (
                    run_id TEXT PRIMARY KEY,
                    suite_id TEXT NOT NULL,
                    name TEXT,
                    status TEXT NOT NULL,
                    reason TEXT,
                    passed INTEGER NOT NULL DEFAULT 0,
                    failed INTEGER NOT NULL DEFAULT 0,
                    known_failed INTEGER NOT NULL DEFAULT 0,
                    running INTEGER NOT NULL DEFAULT 0,
                    skipped INTEGER NOT NULL DEFAULT 0,
                    total INTEGER NOT NULL DEFAULT 0,
                    elapsed_ms INTEGER,
                    started_at_ms INTEGER NOT NULL,
                    updated_at_ms INTEGER NOT NULL,
                    finished_at_ms INTEGER,
                    engine_sha TEXT,
                    snapshot_json TEXT NOT NULL
                );",
            )
            .unwrap();
            let snap = json!({
                "suite_id": "fast-suite",
                "run_id": "fast-20261223T173030Z",
                "status": "passed",
                "passed": 24,
                "failed": 0,
                "known_failed": 1,
                "running": 0,
                "skipped": 0,
                "total": 25,
                "tests": []
            });
            conn.execute(
                "INSERT INTO scorecard_runs (
                    run_id, suite_id, name, status, passed, failed, known_failed,
                    running, skipped, total, started_at_ms, updated_at_ms, snapshot_json
                ) VALUES ('fast-20261223T173030Z', 'fast-suite', 'Fast suite', 'passed', 24, 0, 1, 0, 0, 25, 1000, 2000, ?1)",
                [snap.to_string()],
            )
            .unwrap();
        }
        let hub = Hub::open_db(&db, None).unwrap();
        let runs = hub.runs();
        assert_eq!(runs.len(), 1);
        assert_eq!(runs[0].suite_name, "Fast suite");
        assert_eq!(runs[0].passed, 24);
        assert_eq!(runs[0].known_failed, 1);
    }

    #[test]
    fn tracks_multiple_runs_and_finds_previous_run_for_delta() {
        let dir = tempfile::tempdir().unwrap();
        let db = dir.path().join("dashboard.sqlite");
        let hub = Hub::open_db(&db, None).unwrap();

        hub.ingest(event("run-1", "suite_started", None, None))
            .unwrap();
        hub.ingest(event("run-1", "test_finished", Some("t1"), Some("failed")))
            .unwrap();
        hub.ingest(event("run-1", "suite_finished", None, Some("failed")))
            .unwrap();

        hub.ingest(event("run-2", "suite_started", None, None))
            .unwrap();
        hub.ingest(event("run-2", "test_finished", Some("t1"), Some("passed")))
            .unwrap();
        hub.ingest(event("run-2", "suite_finished", None, Some("passed")))
            .unwrap();

        let board = hub.board();
        assert_eq!(board.runs.len(), 2);
        assert_eq!(board.snapshot.run_id.as_deref(), Some("run-2"));
        assert_eq!(
            board.previous.as_ref().map(|r| r.run_id.as_str()),
            Some("run-1")
        );
        let old = hub.run_detail("run-1").unwrap();
        assert_eq!(old.run.failed, 1);
    }

    #[test]
    fn computes_pass_rate_with_known_misses_as_non_exact() {
        assert_eq!(compute_pass_rate(22, 0, 1), Some(95.7));
        assert_eq!(compute_pass_rate(0, 0, 0), None);
    }
}
