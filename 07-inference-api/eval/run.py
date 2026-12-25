#!/usr/bin/env python3
"""Single CLI entry point for ASM Flash Next ci, score, diagnose, and compare runs."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from harness.config import default_eval_dir
from harness.oracle import DEFAULT_PI_IMAGE
from harness.runner import run_ci, run_compare, run_diagnose, run_score


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--eval-dir", type=Path, default=default_eval_dir())
    parser.add_argument("--out-dir", type=Path, default=Path("/tmp/asm-eval-runs"))
    sub = parser.add_subparsers(dest="command", required=True)

    ci = sub.add_parser("ci", help="Run deterministic handoff, mutation, and mocked worker CI checks.")
    ci.add_argument("--pi-image", default=DEFAULT_PI_IMAGE)
    ci.add_argument("--oracle-mode", choices=("auto", "docker", "node"), default="auto")

    score = sub.add_parser("score", help="Run isolated Flash Next benchmark and produce a scorecard.")
    score.add_argument("--target", required=True, help="OpenAI-compatible inference base URL.")
    score.add_argument("--model", default=None)
    score.add_argument("--cohort", action="append", dest="cohorts")
    score.add_argument("--regime", action="append", dest="regimes")
    score.add_argument("--max-trials", type=int, default=None)
    score.add_argument("--gpu-host", default="ai.home.arpa")
    score.add_argument("--ssh-user", default="bot")
    score.add_argument("--ssh-key", default="/home/davidroth/.ssh/id_rsa")
    score.add_argument("--allow-idle-prod", action="store_true")
    score.add_argument("--allow-mock", action="store_true")
    score.add_argument("--resume", default=None, help="Existing run_id to resume.")
    score.add_argument("--pi-image", default=DEFAULT_PI_IMAGE)
    score.add_argument("--oracle-mode", choices=("auto", "docker", "node"), default="auto")
    score.add_argument("--suite-id")
    score.add_argument("--run-id")
    score.add_argument("--label")
    score.add_argument("--unique-id")

    diag = sub.add_parser("diagnose", help="Check worker framing, GPU headroom, stateful coverage, and reference availability.")
    diag.add_argument("--gpu-host", default="ai.home.arpa")
    diag.add_argument("--ssh-user", default="bot")
    diag.add_argument("--ssh-key", default="/home/davidroth/.ssh/id_rsa")

    cmp_p = sub.add_parser("compare", help="Produce a paired before/after comparison of two run directories.")
    cmp_p.add_argument("--baseline", type=Path, required=True)
    cmp_p.add_argument("--candidate", type=Path, required=True)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "ci":
        result = run_ci(
            eval_dir=args.eval_dir,
            out_root=args.out_dir,
            pi_image=args.pi_image,
            oracle_mode=args.oracle_mode,
        )
    elif args.command == "score":
        result = run_score(
            eval_dir=args.eval_dir,
            out_root=args.out_dir,
            target_url=args.target,
            model_id=args.model,
            cohort_filter=args.cohorts,
            regime_filter=args.regimes,
            max_trials=args.max_trials,
            allow_idle_prod=args.allow_idle_prod,
            allow_mock=args.allow_mock,
            gpu_host=args.gpu_host,
            ssh_user=args.ssh_user,
            ssh_key=args.ssh_key,
            resume_run_id=args.resume,
            pi_image=args.pi_image,
            oracle_mode=args.oracle_mode,
            scorecard_suite_id=args.suite_id,
            scorecard_run_id=args.run_id,
            scorecard_label=args.label,
            scorecard_unique_id=args.unique_id,
        )
    elif args.command == "diagnose":
        result = run_diagnose(
            eval_dir=args.eval_dir,
            out_root=args.out_dir,
            gpu_host=args.gpu_host,
            ssh_user=args.ssh_user,
            ssh_key=args.ssh_key,
        )
    else:
        result = run_compare(
            baseline_dir=args.baseline,
            candidate_dir=args.candidate,
            out_root=args.out_dir,
        )

    print(json.dumps(result, indent=2, sort_keys=True))
    return 0 if result["outcome"] == "passed" else (2 if result["outcome"] == "blocked" else 1)


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
