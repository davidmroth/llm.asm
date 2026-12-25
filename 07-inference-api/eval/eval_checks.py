#!/usr/bin/env python3
"""Run each Python eval check and publish it as its own scorecard row."""

from __future__ import annotations

import argparse
import sys
import time
import unittest
from pathlib import Path

from harness.config import default_eval_dir
from named_checks import (
    NamedCheck,
    check_description,
    check_title,
    discover_python_checks,
    prepare_eval_imports,
)
from scorecard import ScoreEvent, ScoreSink, default_sink


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--eval-dir", type=Path, default=default_eval_dir())
    parser.add_argument("--list", action="store_true")
    parser.add_argument("--suite-id", default="eval-checks")
    parser.add_argument("--run-id")
    parser.add_argument("--label")
    parser.add_argument("--unique-id")
    parser.add_argument("--no-suite-events", action="store_true")
    parser.add_argument("--expected-total", type=int)
    parser.add_argument("--fail-fast", action="store_true")
    return parser


def python_failure_reason(result: unittest.TestResult) -> str:
    if result.failures:
        return result.failures[0][1].strip().splitlines()[-1]
    if result.errors:
        return result.errors[0][1].strip().splitlines()[-1]
    return "failed"


def run_python_check(check: NamedCheck, eval_dir: Path) -> tuple[bool, str, int]:
    prepare_eval_imports(eval_dir)
    suite = unittest.defaultTestLoader.loadTestsFromName(check.selector)
    result = unittest.TestResult()
    started = time.monotonic()
    suite.run(result)
    elapsed_ms = int((time.monotonic() - started) * 1000)
    if result.wasSuccessful():
        return True, "passed", elapsed_ms
    return False, python_failure_reason(result), elapsed_ms


def publish_suite_started(
    sink: ScoreSink,
    *,
    suite_id: str,
    run_id: str,
    label: str | None,
    unique_id: str | None,
    expected_total: int,
) -> None:
    sink.publish(
        ScoreEvent(
            suite_id=suite_id,
            run_id=run_id,
            label=label,
            unique_id=unique_id,
            kind="suite_started",
            name="Eval checks",
            expected_total=expected_total,
        )
    )


def publish_check_started(
    sink: ScoreSink,
    check: NamedCheck,
    *,
    suite_id: str,
    run_id: str,
    label: str | None,
    unique_id: str | None,
) -> None:
    sink.publish(
        ScoreEvent(
            suite_id=suite_id,
            run_id=run_id,
            label=label,
            unique_id=unique_id,
            kind="test_started",
            test_id=check.test_id,
            name=check_title(check.test_id),
            description=check_description(
                check.test_id,
                "CPU eval check. This test does not use the GPUs.",
            ),
            group=check.group,
            status="running",
        )
    )


def publish_check_finished(
    sink: ScoreSink,
    check: NamedCheck,
    *,
    suite_id: str,
    run_id: str,
    label: str | None,
    unique_id: str | None,
    passed: bool,
    reason: str,
    elapsed_ms: int,
) -> None:
    sink.publish(
        ScoreEvent(
            suite_id=suite_id,
            run_id=run_id,
            label=label,
            unique_id=unique_id,
            kind="test_finished",
            test_id=check.test_id,
            name=check_title(check.test_id),
            description=check_description(
                check.test_id,
                "CPU eval check. This test does not use the GPUs.",
            ),
            group=check.group,
            status="passed" if passed else "failed",
            reason=reason,
            elapsed_ms=elapsed_ms,
        )
    )


def run_python_suite(
    *,
    eval_dir: Path,
    suite_id: str,
    run_id: str,
    label: str | None,
    unique_id: str | None,
    emit_suite_events: bool,
    expected_total: int | None,
    fail_fast: bool,
    sink: ScoreSink | None = None,
) -> int:
    checks = discover_python_checks(eval_dir)
    publisher = sink or default_sink()
    if emit_suite_events:
        publish_suite_started(
            publisher,
            suite_id=suite_id,
            run_id=run_id,
            label=label,
            unique_id=unique_id,
            expected_total=expected_total or len(checks),
        )
    failed = 0
    started_suite = time.monotonic()
    for check in checks:
        print(f"=== {check.test_id} ===", flush=True)
        publish_check_started(
            publisher,
            check,
            suite_id=suite_id,
            run_id=run_id,
            label=label,
            unique_id=unique_id,
        )
        passed, reason, elapsed_ms = run_python_check(check, eval_dir)
        print(f"{check.test_id}: {'pass' if passed else 'fail'}", flush=True)
        publish_check_finished(
            publisher,
            check,
            suite_id=suite_id,
            run_id=run_id,
            label=label,
            unique_id=unique_id,
            passed=passed,
            reason=reason,
            elapsed_ms=elapsed_ms,
        )
        if not passed:
            failed += 1
            if fail_fast:
                break
    if emit_suite_events:
        elapsed_ms = int((time.monotonic() - started_suite) * 1000)
        publisher.publish(
            ScoreEvent(
                suite_id=suite_id,
                run_id=run_id,
                label=label,
                unique_id=unique_id,
                kind="suite_finished",
                status="passed" if failed == 0 else "failed",
                reason="eval checks passed" if failed == 0 else "eval checks failed",
                elapsed_ms=elapsed_ms,
            )
        )
    return 0 if failed == 0 else 1


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    eval_dir = args.eval_dir.resolve()
    if args.list:
        for check in discover_python_checks(eval_dir):
            print(check.test_id)
        return 0
    run_id = args.run_id or f"{args.suite_id}-local"
    return run_python_suite(
        eval_dir=eval_dir,
        suite_id=args.suite_id,
        run_id=run_id,
        label=args.label,
        unique_id=args.unique_id,
        emit_suite_events=not args.no_suite_events,
        expected_total=args.expected_total,
        fail_fast=args.fail_fast,
    )


if __name__ == "__main__":
    sys.exit(main())
