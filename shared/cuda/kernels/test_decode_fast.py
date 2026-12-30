"""Checks that every routed decode speedup matches the reference kernels bit for bit.

Usage: test_decode_fast.py LIBRARY [--cases a,b] [--time] [--report out.json]
"""

import argparse
import json
import sys
from pathlib import Path

from cuda_harness import CudaError, Device
from decode_cases import CASES, build_case
from exact_compare import PROFILES, ExactMismatch, compare_case, time_case
from router_probe import FAST_MODULE, RouterProbe, feature

WORKING_SET = 48 << 20


def was_rewritten(case):
    return any(step.module == FAST_MODULE for step in case.candidate)


def check_case(device, probe, name):
    """Return the first failure message, or None when every profile matches."""
    for seed, profile in enumerate(PROFILES, start=7):
        case = build_case(name, profile, probe, feature, seed)
        if not was_rewritten(case):
            return f"{case.name}: the router kept the reference launches"
        try:
            compare_case(device, case)
        except ExactMismatch as mismatch:
            return str(mismatch)
    return None


def measure_case(device, probe, name):
    case = build_case(name, "normal", probe, feature)
    size = sum(len(data) for data in case.buffers.values())
    return time_case(device, case, copies=max(1, min(8, WORKING_SET // size)), repeats=10)


def evaluate(device, probe, name, timed):
    failure = check_case(device, probe, name)
    row = {"case": name, "features": CASES[name][0], "exact": failure is None, "failure": failure}
    if timed and failure is None:
        row.update(measure_case(device, probe, name))
    return row


def describe(row):
    if not row["exact"]:
        return f"FAIL {row['failure']}"
    if "reference" not in row:
        return f"ok   {row['case']}"
    return f"ok   {row['case']:<18} {row['reference']:8.1f} us -> {row['candidate']:8.1f} us"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("library", type=Path)
    parser.add_argument("--cases", default=",".join(CASES))
    parser.add_argument("--time", action="store_true")
    parser.add_argument("--report", type=Path)
    parser.add_argument("--gpu", type=int, default=0)
    args = parser.parse_args()
    probe, device, rows = RouterProbe(args.library.resolve()), Device(args.gpu), []
    for name in args.cases.split(","):
        try:
            rows.append(evaluate(device, probe, name, args.time))
        except CudaError as error:
            rows.append({"case": name, "features": CASES[name][0], "exact": False,
                         "failure": f"{name}: {error}"})
            device = Device(args.gpu)
        print(describe(rows[-1]), flush=True)
    if args.report:
        args.report.write_text(json.dumps(rows, indent=1))
    return 0 if all(row["exact"] for row in rows) else 1


if __name__ == "__main__":
    sys.exit(main())
