#!/usr/bin/env python3
"""Publish one scorecard event from a shell runner."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

EVAL_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(EVAL_DIR))

from scorecard import ScoreEvent, default_sink, test_description, test_title


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite-id", required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--label")
    parser.add_argument("--unique-id")
    parser.add_argument("--kind", required=True)
    parser.add_argument("--test-id")
    parser.add_argument("--name")
    parser.add_argument("--description")
    parser.add_argument("--group")
    parser.add_argument("--status")
    parser.add_argument("--reason")
    parser.add_argument("--elapsed-ms", type=int)
    parser.add_argument("--expected-total", type=int)
    parser.add_argument("--details-json")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    details = json.loads(args.details_json) if args.details_json else {}
    default_sink().publish(
        ScoreEvent(
            suite_id=args.suite_id,
            run_id=args.run_id,
            label=args.label,
            unique_id=args.unique_id,
            kind=args.kind,
            test_id=args.test_id,
            name=args.name or (test_title(args.test_id) if args.test_id else None),
            description=args.description or (test_description(args.test_id) if args.test_id else None),
            group=args.group,
            status=args.status,
            reason=args.reason,
            elapsed_ms=args.elapsed_ms,
            expected_total=args.expected_total,
            details=details,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
