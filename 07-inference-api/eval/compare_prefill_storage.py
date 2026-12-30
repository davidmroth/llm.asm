"""Compare two worker_prefill_compare.py --storage JSONL runs, excluding decode."""
import argparse
import json
import math
from pathlib import Path

from worker_prefill_compare import request_lengths


def _check_request(row, expected, index):
    if (row["length"], row["cached"]) != expected:
        raise ValueError(f"request {index}: expected length/cache {expected}")
    if not row["output"] or not isinstance(row["output"], list):
        raise ValueError(f"request {index}: missing continuation")
    if not math.isfinite(row["seconds"]) or row["seconds"] <= 0:
        raise ValueError(f"request {index}: invalid prefill time")
    for counter in ("staging_ns", "drive_ns", "uploads", "faults",
                    "model_resident_before", "prefill_read_bytes"):
        if not isinstance(row.get(counter), int) or row[counter] < 0:
            raise ValueError(f"request {index}: invalid {counter}")


def _summarize(rows):
    elapsed = sum(row["seconds"] for row in rows)
    tokens = sum(row["length"] - row["cached"] - 1 for row in rows)
    return {
        "seconds": elapsed,
        "tok_s": tokens / elapsed,
        "uploads": sum(row["uploads"] for row in rows),
        "staging_cpu_s": sum(row["staging_ns"] for row in rows) / 1e9,
        "fault_wait_s": sum(row["drive_ns"] for row in rows) / 1e9,
        "faults": sum(row["faults"] for row in rows),
        "read_mib": sum(row["prefill_read_bytes"] for row in rows) / 2**20,
        "resident_gib_before": [row["model_resident_before"] / 2**30 for row in rows],
    }


def compare_storage(reference, candidate, length=65536, follow_ups=3):
    """Reject incomplete runs and changed predictions before reporting timings."""
    expected = list(request_lengths(length, follow_ups))
    if follow_ups < 1 or len(reference) != len(expected) or len(candidate) != len(expected):
        raise ValueError(f"expected one prompt and {follow_ups} follow-ups per worker")
    for index, shape in enumerate(expected):
        for trial in (reference, candidate):
            _check_request(trial[index], shape, index)
        if reference[index]["output"] != candidate[index]["output"]:
            raise ValueError(f"request {index}: continuation differs")

    report = {}
    for phase, selection in (("prompt", slice(1)), ("cached", slice(1, None))):
        baseline = _summarize(reference[selection])
        experiment = _summarize(candidate[selection])
        report[phase] = {
            "reference": baseline, "candidate": experiment,
            "time_change_pct": 100 * (experiment["seconds"] / baseline["seconds"] - 1),
        }
    return report


def read_trial(path):
    with path.open() as measurements:
        return [json.loads(line) for line in measurements]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--length", type=int, default=65536)
    parser.add_argument("--follow-ups", type=int, choices=range(1, 9), default=3)
    args = parser.parse_args()
    print(json.dumps(compare_storage(read_trial(args.reference), read_trial(args.candidate),
                                     args.length, args.follow_ups), indent=2))
