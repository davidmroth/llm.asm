"""Reduce scorecard events into a live snapshot."""

from __future__ import annotations

from typing import Any

from .event import ScoreEvent


def empty_snapshot() -> dict[str, Any]:
    return {
        "suite_id": None,
        "run_id": None,
        "status": "idle",
        "passed": 0,
        "failed": 0,
        "running": 0,
        "tests": [],
    }


def apply_event(snapshot: dict[str, Any], event: ScoreEvent) -> dict[str, Any]:
    board = {
        "suite_id": snapshot.get("suite_id"),
        "run_id": snapshot.get("run_id"),
        "status": snapshot.get("status") or "idle",
        "tests": [dict(row) for row in snapshot.get("tests") or []],
    }
    if event.kind == "suite_started":
        board = {
            "suite_id": event.suite_id,
            "run_id": event.run_id,
            "status": "running",
            "tests": [],
        }
    elif event.run_id and board.get("run_id") not in {None, event.run_id}:
        board = {
            "suite_id": event.suite_id,
            "run_id": event.run_id,
            "status": "running",
            "tests": [],
        }
    if event.kind == "test_started":
        _upsert_test(board, event, status="running")
        board["status"] = "running"
    elif event.kind == "test_finished":
        _upsert_test(board, event, status=event.status or "failed")
    elif event.kind == "suite_finished":
        board["status"] = event.status or ("failed" if _count(board, "failed") else "passed")
    return _with_counts(board)


def _upsert_test(board: dict[str, Any], event: ScoreEvent, *, status: str) -> None:
    rows = board["tests"]
    row = {
        "test_id": event.test_id,
        "name": event.name or event.test_id,
        "status": status,
        "reason": event.reason,
        "elapsed_ms": event.elapsed_ms,
        "details": event.details,
    }
    for index, existing in enumerate(rows):
        if existing.get("test_id") == event.test_id:
            rows[index] = {**existing, **{key: value for key, value in row.items() if value is not None}}
            return
    rows.append(row)


def _count(board: dict[str, Any], status: str) -> int:
    return sum(1 for row in board.get("tests") or [] if row.get("status") == status)


def _with_counts(board: dict[str, Any]) -> dict[str, Any]:
    board["passed"] = _count(board, "passed")
    board["failed"] = _count(board, "failed")
    board["running"] = _count(board, "running")
    return board
