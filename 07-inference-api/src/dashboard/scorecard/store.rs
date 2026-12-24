//! SQLite persistence for scorecard runs and events.
//!
//! Runs live in their own tables inside the dashboard database so live test
//! history survives API restarts without rewriting the scheduler snapshot.

use super::{RunSummary, ScoreEvent, Snapshot, format_suite_name};
use rusqlite::{Connection, OptionalExtension, params};
use std::{
    collections::HashSet,
    io::{self, Error},
    path::Path,
};

const MAX_STORED_RUNS: i64 = 100;

const SCHEMA: &str = "
CREATE TABLE IF NOT EXISTS scorecard_runs (
    run_id TEXT PRIMARY KEY,
    suite_id TEXT NOT NULL,
    label TEXT,
    unique_id TEXT,
    suite_name TEXT,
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
);
CREATE INDEX IF NOT EXISTS idx_scorecard_runs_started
    ON scorecard_runs (started_at_ms DESC, run_id DESC);

CREATE TABLE IF NOT EXISTS scorecard_events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id TEXT NOT NULL,
    suite_id TEXT NOT NULL,
    kind TEXT NOT NULL,
    test_id TEXT,
    created_at_ms INTEGER NOT NULL,
    payload_json TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_scorecard_events_run
    ON scorecard_events (run_id, id ASC);
";

pub struct Store {
    conn: Connection,
}

impl Store {
    pub fn open_file(path: &Path) -> io::Result<Self> {
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent)?;
        }
        let conn = Connection::open(path).map_err(Error::other)?;
        Self::init(conn)
    }

    pub fn in_memory() -> io::Result<Self> {
        let conn = Connection::open_in_memory().map_err(Error::other)?;
        Self::init(conn)
    }

    fn init(conn: Connection) -> io::Result<Self> {
        conn.busy_timeout(std::time::Duration::from_secs(5))
            .map_err(Error::other)?;
        let _ = conn.pragma_update(None, "journal_mode", "WAL");
        conn.execute_batch(SCHEMA).map_err(Error::other)?;
        migrate_columns(&conn)?;
        Ok(Self { conn })
    }

    pub fn record(&self, event: &ScoreEvent, snapshot: &Snapshot, now_ms: u64) -> io::Result<()> {
        let tx = self.conn.unchecked_transaction().map_err(Error::other)?;
        let event_json = serde_json::to_string(event).map_err(Error::other)?;
        let snapshot_json = serde_json::to_string(snapshot).map_err(Error::other)?;
        tx.execute(
            "INSERT INTO scorecard_events (run_id, suite_id, kind, test_id, created_at_ms, payload_json)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6)",
            params![
                event.run_id,
                event.suite_id,
                event.kind,
                event.test_id,
                now_ms as i64,
                event_json,
            ],
        )
        .map_err(Error::other)?;
        let run_id = snapshot.run_id.as_deref().unwrap_or(&event.run_id);
        let suite_id = snapshot.suite_id.as_deref().unwrap_or(&event.suite_id);
        let suite_name = if snapshot.suite_name.is_empty() {
            format_suite_name(
                suite_id,
                snapshot.label.as_deref(),
                snapshot.unique_id.as_deref(),
                run_id,
            )
        } else {
            snapshot.suite_name.clone()
        };
        let started_at_ms = snapshot.started_at_ms.unwrap_or(now_ms) as i64;
        let updated_at_ms = snapshot.updated_at_ms.unwrap_or(now_ms) as i64;
        tx.execute(
            "INSERT INTO scorecard_runs (
                run_id, suite_id, label, unique_id, suite_name, name, status, reason,
                passed, failed, known_failed, running, skipped, total,
                elapsed_ms, started_at_ms, updated_at_ms, finished_at_ms,
                engine_sha, snapshot_json
            ) VALUES (
                ?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8,
                ?9, ?10, ?11, ?12, ?13, ?14,
                ?15, ?16, ?17, ?18,
                ?19, ?20
            )
            ON CONFLICT(run_id) DO UPDATE SET
                suite_id = excluded.suite_id,
                label = COALESCE(excluded.label, scorecard_runs.label),
                unique_id = COALESCE(excluded.unique_id, scorecard_runs.unique_id),
                suite_name = excluded.suite_name,
                name = COALESCE(excluded.name, scorecard_runs.name),
                status = excluded.status,
                reason = excluded.reason,
                passed = excluded.passed,
                failed = excluded.failed,
                known_failed = excluded.known_failed,
                running = excluded.running,
                skipped = excluded.skipped,
                total = excluded.total,
                elapsed_ms = excluded.elapsed_ms,
                updated_at_ms = excluded.updated_at_ms,
                finished_at_ms = excluded.finished_at_ms,
                engine_sha = COALESCE(scorecard_runs.engine_sha, excluded.engine_sha),
                snapshot_json = excluded.snapshot_json",
            params![
                run_id,
                suite_id,
                snapshot.label,
                snapshot.unique_id,
                suite_name,
                snapshot.name,
                snapshot.status,
                snapshot.reason,
                snapshot.passed as i64,
                snapshot.failed as i64,
                snapshot.known_failed as i64,
                snapshot.running as i64,
                snapshot.skipped as i64,
                snapshot.total as i64,
                snapshot.elapsed_ms.map(|v| v as i64),
                started_at_ms,
                updated_at_ms,
                snapshot.finished_at_ms.map(|v| v as i64),
                snapshot.engine_sha,
                snapshot_json,
            ],
        )
        .map_err(Error::other)?;
        prune_old_runs(&tx)?;
        tx.commit().map_err(Error::other)?;
        Ok(())
    }

    pub fn load_latest(&self) -> io::Result<Option<Snapshot>> {
        let json: Option<String> = self
            .conn
            .query_row(
                "SELECT snapshot_json FROM scorecard_runs
                 ORDER BY updated_at_ms DESC, started_at_ms DESC, run_id DESC
                 LIMIT 1",
                [],
                |row| row.get(0),
            )
            .optional()
            .map_err(Error::other)?;
        decode_snapshot(json)
    }

    pub fn load_run(&self, run_id: &str) -> io::Result<Option<Snapshot>> {
        let json: Option<String> = self
            .conn
            .query_row(
                "SELECT snapshot_json FROM scorecard_runs WHERE run_id = ?1",
                params![run_id],
                |row| row.get(0),
            )
            .optional()
            .map_err(Error::other)?;
        decode_snapshot(json)
    }

    pub fn list_runs(&self, limit: usize) -> io::Result<Vec<RunSummary>> {
        let mut stmt = self
            .conn
            .prepare(
                "SELECT run_id, suite_id, label, unique_id, suite_name, name, status, reason,
                        passed, failed, known_failed, running, skipped, total,
                        elapsed_ms, started_at_ms, finished_at_ms, engine_sha
                 FROM scorecard_runs
                 ORDER BY started_at_ms DESC, updated_at_ms DESC, run_id DESC
                 LIMIT ?1",
            )
            .map_err(Error::other)?;
        let rows = stmt
            .query_map(params![limit as i64], |row| {
                let run_id: String = row.get(0)?;
                let suite_id: String = row.get(1)?;
                let label: Option<String> = row.get(2)?;
                let unique_id: Option<String> = row.get(3)?;
                let stored_name: Option<String> = row.get(4)?;
                let suite_name = stored_name
                    .filter(|s| !s.is_empty())
                    .unwrap_or_else(|| {
                        format_suite_name(&suite_id, label.as_deref(), unique_id.as_deref(), &run_id)
                    });
                let passed = row.get::<_, i64>(8)? as usize;
                let failed = row.get::<_, i64>(9)? as usize;
                let known_failed = row.get::<_, i64>(10)? as usize;
                let running = row.get::<_, i64>(11)? as usize;
                let skipped = row.get::<_, i64>(12)? as usize;
                let total = row.get::<_, i64>(13)? as usize;
                let elapsed_ms = row.get::<_, Option<i64>>(14)?.map(|v| v as u64);
                let started_at_ms = row.get::<_, i64>(15)? as u64;
                let finished_at_ms = row.get::<_, Option<i64>>(16)?.map(|v| v as u64);
                Ok(RunSummary {
                    run_id,
                    suite_id,
                    label,
                    unique_id,
                    suite_name,
                    name: row.get(5)?,
                    status: row.get(6)?,
                    reason: row.get(7)?,
                    passed,
                    failed,
                    known_failed,
                    running,
                    skipped,
                    total,
                    pass_rate_pct: super::compute_pass_rate(passed, failed, known_failed),
                    elapsed_ms,
                    started_at_ms: Some(started_at_ms),
                    finished_at_ms,
                    engine_sha: row.get(17)?,
                })
            })
            .map_err(Error::other)?;
        let mut out = Vec::new();
        for row in rows {
            out.push(row.map_err(Error::other)?);
        }
        Ok(out)
    }

    #[cfg(test)]
    pub fn event_count(&self, run_id: &str) -> io::Result<i64> {
        self.conn
            .query_row(
                "SELECT COUNT(*) FROM scorecard_events WHERE run_id = ?1",
                params![run_id],
                |row| row.get(0),
            )
            .map_err(Error::other)
    }
}

fn decode_snapshot(json: Option<String>) -> io::Result<Option<Snapshot>> {
    let Some(text) = json else {
        return Ok(None);
    };
    let mut snapshot: Snapshot = serde_json::from_str(&text)
        .map_err(|err| Error::other(format!("corrupt scorecard snapshot: {err}")))?;
    if snapshot.suite_name.is_empty()
        && let (Some(suite_id), Some(run_id)) = (&snapshot.suite_id, &snapshot.run_id)
    {
        snapshot.suite_name = format_suite_name(
            suite_id,
            snapshot.label.as_deref(),
            snapshot.unique_id.as_deref(),
            run_id,
        );
    }
    Ok(Some(snapshot))
}

fn migrate_columns(conn: &Connection) -> io::Result<()> {
    let mut stmt = conn
        .prepare("PRAGMA table_info(scorecard_runs)")
        .map_err(Error::other)?;
    let existing: HashSet<String> = stmt
        .query_map([], |row| row.get::<_, String>(1))
        .map_err(Error::other)?
        .collect::<Result<_, _>>()
        .map_err(Error::other)?;
    drop(stmt);
    for (name, sql) in [
        ("label", "ALTER TABLE scorecard_runs ADD COLUMN label TEXT"),
        ("unique_id", "ALTER TABLE scorecard_runs ADD COLUMN unique_id TEXT"),
        ("suite_name", "ALTER TABLE scorecard_runs ADD COLUMN suite_name TEXT"),
    ] {
        if !existing.contains(name) {
            conn.execute(sql, []).map_err(Error::other)?;
        }
    }
    Ok(())
}

fn prune_old_runs(tx: &rusqlite::Transaction<'_>) -> io::Result<()> {
    tx.execute(
        "DELETE FROM scorecard_events WHERE run_id IN (
            SELECT run_id FROM scorecard_runs
            ORDER BY started_at_ms DESC, updated_at_ms DESC, run_id DESC
            LIMIT -1 OFFSET ?1
        )",
        params![MAX_STORED_RUNS],
    )
    .map_err(Error::other)?;
    tx.execute(
        "DELETE FROM scorecard_runs WHERE run_id IN (
            SELECT run_id FROM scorecard_runs
            ORDER BY started_at_ms DESC, updated_at_ms DESC, run_id DESC
            LIMIT -1 OFFSET ?1
        )",
        params![MAX_STORED_RUNS],
    )
    .map_err(Error::other)?;
    Ok(())
}
