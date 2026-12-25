"""Reduce scorecard events into a live snapshot."""

from __future__ import annotations

from typing import Any

from .catalog import enrich_snapshot, suite_title, test_description, test_title
from .event import ScoreEvent


def format_suite_name(
    suite_id: str | None,
    label: str | None,
    unique_id: str | None,
    run_id: str | None,
) -> str:
    """Return the human suite title. Label, unique id, and run id stay separate fields."""
    del label, unique_id, run_id
    return suite_title(suite_id)


def empty_snapshot() -> dict[str, Any]:
    return {
        "suite_id": None,
        "label": None,
        "unique_id": None,
        "suite_name": None,
        "run_id": None,
        "name": None,
        "status": "idle",
        "reason": None,
        "passed": 0,
        "failed": 0,
        "known_failed": 0,
        "running": 0,
        "skipped": 0,
        "total": 0,
        "tests": [],
    }


def apply_event(snapshot: dict[str, Any], event: ScoreEvent) -> dict[str, Any]:
    reset = event.kind == "suite_started" or (
        snapshot.get("run_id") not in {None, event.run_id}
    )
    if reset:
        board: dict[str, Any] = {
            "suite_id": event.suite_id,
            "label": event.label,
            "unique_id": event.unique_id,
            "run_id": event.run_id,
            "name": event.name,
            "status": "running",
            "reason": event.reason,
            "total": event.expected_total or 0,
            "tests": [],
            "trigger_id": event.trigger_id,
            "trigger_suite_id": event.trigger_suite_id,
            "trigger_started_at_ms": event.trigger_started_at_ms,
        }
    else:
        board = {
            "suite_id": snapshot.get("suite_id") or event.suite_id,
            "label": event.label if event.label is not None else snapshot.get("label"),
            "unique_id": event.unique_id if event.unique_id is not None else snapshot.get("unique_id"),
            "run_id": snapshot.get("run_id") or event.run_id,
            "name": snapshot.get("name"),
            "status": snapshot.get("status") or "idle",
            "reason": snapshot.get("reason"),
            "total": int(snapshot.get("total") or 0),
            "tests": [dict(row) for row in snapshot.get("tests") or []],
            "trigger_id": event.trigger_id or snapshot.get("trigger_id"),
            "trigger_suite_id": event.trigger_suite_id or snapshot.get("trigger_suite_id"),
            "trigger_started_at_ms": event.trigger_started_at_ms or snapshot.get("trigger_started_at_ms"),
        }
        if event.expected_total and event.expected_total > board["total"]:
            board["total"] = event.expected_total
    board["suite_name"] = format_suite_name(
        board.get("suite_id"),
        board.get("label"),
        board.get("unique_id"),
        board.get("run_id"),
    )

    if event.kind == "suite_started":
        board["status"] = "running"
    elif event.kind == "test_started":
        _upsert_test(board, event, status="running")
        board["status"] = "running"
    elif event.kind == "test_finished":
        _upsert_test(board, event, status=_normalize_status(event))
    elif event.kind == "suite_finished":
        if event.reason is not None:
            board["reason"] = event.reason
        board["status"] = event.status or ("failed" if _count(board, "failed") else "passed")
    return enrich_snapshot(_with_counts(board))


def _normalize_status(event: ScoreEvent) -> str:
    raw = event.status or "failed"
    if raw == "failed" and bool((event.details or {}).get("known_miss")):
        return "known_miss"
    return raw


def _upsert_test(board: dict[str, Any], event: ScoreEvent, *, status: str) -> None:
    rows = board["tests"]
    row = {
        "test_id": event.test_id,
        "name": test_title(event.test_id, event.name),
        "description": test_description(event.test_id, event.description),
        "group": event.group,
        "status": status,
        "reason": event.reason,
        "elapsed_ms": event.elapsed_ms,
        "details": event.details,
    }
    for index, existing in enumerate(rows):
        if existing.get("test_id") == event.test_id:
            merged = dict(existing)
            for key, value in row.items():
                if key == "details":
                    if value:
                        merged["details"] = value
                elif value is not None:
                    merged[key] = value
            rows[index] = merged
            return
    rows.append(row)


def _count(board: dict[str, Any], status: str) -> int:
    return sum(1 for row in board.get("tests") or [] if row.get("status") == status)


def _with_counts(board: dict[str, Any]) -> dict[str, Any]:
    board["passed"] = _count(board, "passed")
    board["failed"] = _count(board, "failed")
    board["known_failed"] = _count(board, "known_miss")
    board["running"] = _count(board, "running")
    board["skipped"] = _count(board, "skipped")
    board["total"] = max(int(board.get("total") or 0), len(board.get("tests") or []))
    return board
