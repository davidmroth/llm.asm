"""One behavior per test for the live scorecard event model."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

EVAL_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(EVAL_DIR))

from scorecard import (
    FileSink,
    MemorySink,
    ScoreEvent,
    ScorecardError,
    apply_event,
    empty_snapshot,
    parse_event,
)


class ScorecardEventTests(unittest.TestCase):
    def test_it_rejects_an_unknown_event_kind(self) -> None:
        with self.assertRaises(ScorecardError):
            parse_event({"suite_id": "fast", "run_id": "run-1", "kind": "exploded"})

    def test_it_requires_a_test_id_when_a_test_finishes(self) -> None:
        with self.assertRaises(ScorecardError):
            parse_event({"suite_id": "fast", "run_id": "run-1", "kind": "test_finished", "status": "failed"})


class ScorecardBoardTests(unittest.TestCase):
    def test_a_failed_test_keeps_the_reason(self) -> None:
        snapshot = apply_event(
            empty_snapshot(),
            ScoreEvent(suite_id="fast", run_id="run-1", kind="suite_started"),
        )
        snapshot = apply_event(
            snapshot,
            ScoreEvent(
                suite_id="fast",
                run_id="run-1",
                kind="test_finished",
                test_id="quick-mixed",
                name="quick-mixed",
                status="failed",
                reason="whitespace_indent_mismatch",
            ),
        )
        self.assertEqual(snapshot["failed"], 1)
        self.assertEqual(snapshot["tests"][0]["reason"], "whitespace_indent_mismatch")

    def test_a_new_suite_clears_the_previous_rows(self) -> None:
        snapshot = apply_event(
            empty_snapshot(),
            ScoreEvent(
                suite_id="fast",
                run_id="run-1",
                kind="test_finished",
                test_id="old",
                status="passed",
            ),
        )
        snapshot = apply_event(
            snapshot,
            ScoreEvent(suite_id="fast", run_id="run-2", kind="suite_started"),
        )
        self.assertEqual(snapshot["run_id"], "run-2")
        self.assertEqual(snapshot["tests"], [])


class ScorecardSinkTests(unittest.TestCase):
    def test_memory_sink_records_pass_and_fail(self) -> None:
        sink = MemorySink()
        sink.publish(ScoreEvent(suite_id="fast", run_id="run-1", kind="suite_started"))
        sink.publish(
            ScoreEvent(
                suite_id="fast",
                run_id="run-1",
                kind="test_finished",
                test_id="unit-tests",
                status="passed",
            )
        )
        sink.publish(
            ScoreEvent(
                suite_id="fast",
                run_id="run-1",
                kind="test_finished",
                test_id="quick-mixed",
                status="failed",
                reason="whitespace_indent_mismatch",
            )
        )
        self.assertEqual(sink.snapshot["passed"], 1)
        self.assertEqual(sink.snapshot["failed"], 1)

    def test_file_sink_writes_events_and_snapshot(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            sink = FileSink(Path(tmp))
            sink.publish(ScoreEvent(suite_id="fast", run_id="run-1", kind="suite_started"))
            sink.publish(
                ScoreEvent(
                    suite_id="fast",
                    run_id="run-1",
                    kind="test_finished",
                    test_id="harness-ci",
                    status="passed",
                    elapsed_ms=12,
                )
            )
            events = (Path(tmp) / "events.jsonl").read_text(encoding="utf-8").strip().splitlines()
            snapshot = json.loads((Path(tmp) / "snapshot.json").read_text(encoding="utf-8"))
        self.assertEqual(len(events), 2)
        self.assertEqual(snapshot["passed"], 1)
        self.assertEqual(snapshot["tests"][0]["test_id"], "harness-ci")


if __name__ == "__main__":
    unittest.main()
