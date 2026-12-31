"""Score repeated worker_snapshot_compare.py trials of two builds.

Usage: compare_snapshot_trials.py --reference A1 A2 --candidate B1 B2
"""
import argparse
import json
import sys
from pathlib import Path

from compare_prefill_storage import read_trial
from gpu_math_scores import ScoreError

IDENTITY = ("case", "length", "cached", "output", "snapshot_depth", "snapshot_sha256")
PHASES = ("cold", "followup", "restored")
# Short follow-ups mostly move experts, so their times vary between runs.
MIN_TOLERANCE = 0.05


def identity(trial):
    return [tuple(row.get(field) for field in IDENTITY) for row in trial]


def require_complete(trial):
    if not trial or trial[0]["case"] != "cold" or trial[-1]["case"] != "restored":
        raise ScoreError("a trial must run from a cold prompt through a restore")
    for row in trial:
        if not row.get("output") or not row.get("snapshot_sha256"):
            raise ScoreError(f"{row['case']} lacks output or a checkpoint")


def phase_seconds(trial, phase):
    return sum(row["seconds"] for row in trial if row["case"].split("-")[0] == phase)


def phase_tokens(trial, phase):
    return sum(row["length"] - row["cached"] - 1 for row in trial if row["case"].split("-")[0] == phase)


def average(values):
    return sum(values) / len(values)


def compare_phase(reference, candidate, phase):
    before = [phase_seconds(trial, phase) for trial in reference]
    after = [phase_seconds(trial, phase) for trial in candidate]
    old, new, tokens = average(before), average(after), phase_tokens(reference[0], phase)
    tolerance = max(MIN_TOLERANCE, (max(before) - min(before)) / old)
    return dict(reference_s=old, candidate_s=new, reference_tok_s=tokens / old, candidate_tok_s=tokens / new,
                speedup=old / new, tolerance=tolerance, slower=new > old * (1 + tolerance))


def compare_trials(reference, candidate):
    """Per-phase speed of both builds. Raises when any output or checkpoint differs."""
    if not reference or not candidate:
        raise ScoreError("both builds need at least one trial")
    for trial in reference + candidate:
        require_complete(trial)
        if identity(trial) != identity(reference[0]):
            raise ScoreError("output or checkpoint differs between trials")
    phases = {phase: compare_phase(reference, candidate, phase) for phase in PHASES}
    passed = phases["cold"]["speedup"] > 1 and not any(p["slower"] for p in phases.values())
    return dict(passed=passed, phases=phases)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", nargs="+", type=Path, required=True)
    parser.add_argument("--candidate", nargs="+", type=Path, required=True)
    args = parser.parse_args()
    report = compare_trials([read_trial(p) for p in args.reference], [read_trial(p) for p in args.candidate])
    print(json.dumps(report, indent=1))
    sys.exit(0 if report["passed"] else 1)


if __name__ == "__main__":
    main()
