"""Scorecard events shared by every test runner."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


EVENT_KINDS = (
    "suite_started",
    "test_started",
    "test_finished",
    "suite_finished",
)
TEST_STATUSES = ("running", "passed", "failed", "skipped")


class ScorecardError(ValueError):
    """Raised when a scorecard event is incomplete or unknown."""


@dataclass(frozen=True)
class ScoreEvent:
    suite_id: str
    run_id: str
    kind: str
    test_id: str | None = None
    name: str | None = None
    status: str | None = None
    reason: str | None = None
    elapsed_ms: int | None = None
    details: dict[str, Any] = field(default_factory=dict)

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
    return ScoreEvent(
        suite_id=suite_id,
        run_id=run_id,
        kind=kind,
        test_id=None if raw.get("test_id") is None else str(raw["test_id"]),
        name=None if raw.get("name") is None else str(raw["name"]),
        status=None if status is None else str(status),
        reason=None if raw.get("reason") is None else str(raw["reason"]),
        elapsed_ms=None if elapsed is None else int(elapsed),
        details=dict(raw.get("details") or {}),
    )
