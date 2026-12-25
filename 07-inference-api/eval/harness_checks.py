#!/usr/bin/env python3
"""Publish each harness CI check as its own scorecard row."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any

from eval_checks import (
    publish_check_finished,
    publish_check_started,
)
from harness.config import EvalConfigError, default_eval_dir, load_manifest, load_mutations, load_tasks
from harness.handoff import run_handoff_suite
from harness.oracle import DEFAULT_PI_IMAGE, OracleError
from harness.worker_parity import run_mock_worker_protocol_checks
from named_checks import NamedCheck, discover_harness_checks
from scorecard import ScoreSink, default_sink


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--eval-dir", type=Path, default=default_eval_dir())
    parser.add_argument("--out-dir", type=Path, default=Path("/tmp/asm-eval-runs"))
    parser.add_argument("--list", action="store_true")
    parser.add_argument("--suite-id", default="eval-checks")
    parser.add_argument("--run-id")
    parser.add_argument("--label")
    parser.add_argument("--unique-id")
    parser.add_argument("--oracle-mode", choices=("auto", "docker", "node"), default="auto")
    parser.add_argument("--pi-image", default=DEFAULT_PI_IMAGE)
    return parser


def result_index(rows: list[dict[str, Any]], key: str) -> dict[str, dict[str, Any]]:
    return {str(row[key]): row for row in rows}


def harness_outcome(check: NamedCheck, details: dict[str, Any]) -> tuple[bool, str]:
    handoff = details.get("handoff") or {}
    worker_mock = details.get("worker_mock_protocol") or {}
    if check.group == "handoff":
        row = result_index(handoff.get("valid_checks") or [], "task_id").get(check.selector)
        if row is None:
            return False, "handoff result missing"
        return bool(row.get("passed")), "passed" if row.get("passed") else str(row.get("error") or "handoff failed")
    if check.group == "mutations":
        row = result_index(handoff.get("mutation_checks") or [], "mutation_id").get(check.selector)
        if row is None:
            return False, "mutation result missing"
        return bool(row.get("detected")), "passed" if row.get("detected") else str(row.get("failure_class") or "mutation missed")
    row = result_index(worker_mock.get("checks") or [], "name").get(check.selector)
    if row is None:
        return False, "mocked worker result missing"
    return bool(row.get("passed")), "passed" if row.get("passed") else "mocked worker check failed"


def publish_harness_results(
    checks: list[NamedCheck],
    details: dict[str, Any],
    *,
    sink: ScoreSink,
    suite_id: str,
    run_id: str,
    label: str | None,
    unique_id: str | None,
    elapsed_ms: int,
) -> int:
    failed = 0
    per_check_ms = max(1, elapsed_ms // max(1, len(checks)))
    for check in checks:
        publish_check_started(
            sink,
            check,
            suite_id=suite_id,
            run_id=run_id,
            label=label,
            unique_id=unique_id,
        )
        passed, reason = harness_outcome(check, details)
        print(f"{check.test_id}: {'pass' if passed else 'fail'}", flush=True)
        publish_check_finished(
            sink,
            check,
            suite_id=suite_id,
            run_id=run_id,
            label=label,
            unique_id=unique_id,
            passed=passed,
            reason=reason,
            elapsed_ms=per_check_ms,
        )
        if not passed:
            failed += 1
    return failed


def load_harness_details(
    *,
    eval_dir: Path,
    out_dir: Path,
    pi_image: str,
    oracle_mode: str,
) -> dict[str, Any]:
    details: dict[str, Any] = {
        "worker_mock_protocol": run_mock_worker_protocol_checks(),
    }
    try:
        manifest = load_manifest(eval_dir)
        tasks = load_tasks(manifest, eval_dir, verify_hashes=True)
        mutations = load_mutations(manifest, eval_dir)
        details["handoff"] = run_handoff_suite(
            tasks,
            mutations,
            eval_dir=eval_dir,
            pi_image=pi_image,
            oracle_mode=oracle_mode,
        )
    except (OracleError, EvalConfigError, OSError) as exc:
        print(f"harness handoff failed to start: {exc}", flush=True)
        details["handoff"] = {}
    return details


def run_harness_suite(
    *,
    eval_dir: Path,
    out_dir: Path,
    suite_id: str,
    run_id: str,
    label: str | None,
    unique_id: str | None,
    oracle_mode: str,
    pi_image: str,
    sink: ScoreSink | None = None,
) -> int:
    checks = discover_harness_checks(eval_dir)
    publisher = sink or default_sink()
    started = time.monotonic()
    details = load_harness_details(
        eval_dir=eval_dir,
        out_dir=out_dir,
        pi_image=pi_image,
        oracle_mode=oracle_mode,
    )
    elapsed_ms = int((time.monotonic() - started) * 1000)
    failed = publish_harness_results(
        checks,
        details,
        sink=publisher,
        suite_id=suite_id,
        run_id=run_id,
        label=label,
        unique_id=unique_id,
        elapsed_ms=elapsed_ms,
    )
    return 0 if failed == 0 else 1


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    eval_dir = args.eval_dir.resolve()
    if args.list:
        for check in discover_harness_checks(eval_dir):
            print(check.test_id)
        return 0
    run_id = args.run_id or f"{args.suite_id}-local"
    return run_harness_suite(
        eval_dir=eval_dir,
        out_dir=args.out_dir,
        suite_id=args.suite_id,
        run_id=run_id,
        label=args.label,
        unique_id=args.unique_id,
        oracle_mode=args.oracle_mode,
        pi_image=args.pi_image,
    )


if __name__ == "__main__":
    sys.exit(main())
