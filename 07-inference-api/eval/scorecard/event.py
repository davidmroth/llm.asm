"""Scorecard events shared by every test runner."""

from __future__ import annotations

import os
from dataclasses import asdict, dataclass, field, replace
from typing import Any


EVENT_KINDS = (
    "suite_started",
    "test_started",
    "test_finished",
    "suite_finished",
)
TEST_STATUSES = ("running", "passed", "failed", "known_miss", "skipped")


class ScorecardError(ValueError):
    """Raised when a scorecard event is incomplete or unknown."""


@dataclass(frozen=True)
class ScoreEvent:
    suite_id: str
    run_id: str
    kind: str
    label: str | None = None
    unique_id: str | None = None
    test_id: str | None = None
    name: str | None = None
    description: str | None = None
    group: str | None = None
    status: str | None = None
    reason: str | None = None
    elapsed_ms: int | None = None
    expected_total: int | None = None
    details: dict[str, Any] = field(default_factory=dict)
    trigger_id: str | None = None
    trigger_suite_id: str | None = None
    trigger_started_at_ms: int | None = None

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        return {key: value for key, value in payload.items() if value is not None and value != {}}


def parse_event(raw: dict[str, Any]) -> ScoreEvent:
    kind = str(raw.get("kind") or "")
    if kind not in EVENT_KINDS:
        raise ScorecardError(f"unknown scorecard event kind: {kind}")
    suite_id = str(raw.get("suite_id") or "").strip()
    run_id = str(raw.get("run_id") or "").strip()
    if not suite_id or not run_id:
        raise ScorecardError("scorecard events need suite_id and run_id")
    status = raw.get("status")
    if status is not None and status not in TEST_STATUSES:
        raise ScorecardError(f"unknown scorecard status: {status}")
    if kind in {"test_started", "test_finished"} and not raw.get("test_id"):
        raise ScorecardError(f"{kind} needs a test_id")
    elapsed = raw.get("elapsed_ms")
    expected_total = raw.get("expected_total")
    return ScoreEvent(
        suite_id=suite_id,
        run_id=run_id,
        kind=kind,
        label=None if raw.get("label") is None else str(raw["label"]),
        unique_id=None if raw.get("unique_id") is None else str(raw["unique_id"]),
        test_id=None if raw.get("test_id") is None else str(raw["test_id"]),
        name=None if raw.get("name") is None else str(raw["name"]),
        description=None if raw.get("description") is None else str(raw["description"]),
        group=None if raw.get("group") is None else str(raw["group"]),
        status=None if status is None else str(status),
        reason=None if raw.get("reason") is None else str(raw["reason"]),
        elapsed_ms=None if elapsed is None else int(elapsed),
        expected_total=None if expected_total is None else int(expected_total),
        details=dict(raw.get("details") or {}),
        trigger_id=None if raw.get("trigger_id") is None else str(raw["trigger_id"]),
        trigger_suite_id=None if raw.get("trigger_suite_id") is None else str(raw["trigger_suite_id"]),
        trigger_started_at_ms=None
        if raw.get("trigger_started_at_ms") is None
        else int(raw["trigger_started_at_ms"]),
    )


def stamp_trigger(event: ScoreEvent) -> ScoreEvent:
    if event.trigger_id:
        return event
    trigger_id = os.environ.get("ASM_SCORECARD_TRIGGER_ID", "").strip()
    if not trigger_id:
        return event
    started = os.environ.get("ASM_SCORECARD_TRIGGER_STARTED_MS", "").strip()
    suite_id = os.environ.get("ASM_SCORECARD_TRIGGER_SUITE_ID", "").strip() or event.suite_id
    return replace(
        event,
        trigger_id=trigger_id,
        trigger_suite_id=suite_id,
        trigger_started_at_ms=int(started) if started.isdigit() else event.trigger_started_at_ms,
    )
