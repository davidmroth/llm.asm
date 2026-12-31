"""Checks that routed prefill steps match the reference kernels bit for bit.

Steps without a replacement run twice, which proves the case is deterministic.

Usage: test_prefill_fast.py LIBRARY [--cases a,b] [--rewritten] [--time] [--report out.json]
"""

import argparse
import json
import sys
from pathlib import Path

from cuda_harness import CudaError, Device
from exact_compare import PROFILES, ExactMismatch, compare_case, time_case
from prefill_cases import CASES, build_case
from router_probe import PREFILL_ALL, PREFILL_MODULE, RouterProbe
from test_decode_fast import WORKING_SET, describe


def schedule(spec):
    """(length, profile, seed) runs: every profile on short lengths, one at full size."""
    runs = [(length, profile, seed) for length in spec.lengths for seed, profile in enumerate(PROFILES, 7)]
    return runs + [(spec.full, "normal", 7)]


def replacements(case):
    return sorted({step.kernel for step in case.candidate if step.module == PREFILL_MODULE})


def measure_case(device, case):
    size = sum(len(data) for data in case.buffers.values())
    return time_case(device, case, copies=max(1, min(4, WORKING_SET // size)), repeats=3)


def evaluate(device, probe, name, timed, only_rewritten):
    used = set()
    row = {"case": name, "exact": True, "failure": None, "replaced": []}
    for length, profile, seed in schedule(CASES[name]):
        case = build_case(name, profile, length, probe, PREFILL_ALL, seed)
        replaced = replacements(case)
        used.update(replaced)
        if only_rewritten and not replaced:
            continue
        try:
            compare_case(device, case)
        except ExactMismatch as mismatch:
            return {**row, "exact": False, "failure": f"{case.name}: {mismatch}"}
    row["replaced"] = sorted(used)
    if timed and (used or not only_rewritten):
        row.update(measure_case(device, case))
    return row


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("library", type=Path)
    parser.add_argument("--cases", default=",".join(CASES))
    parser.add_argument("--rewritten", action="store_true", help="skip runs the router left unchanged")
    parser.add_argument("--time", action="store_true")
    parser.add_argument("--report", type=Path)
    parser.add_argument("--gpu", type=int, default=0)
    args = parser.parse_args()
    probe, device, rows = RouterProbe(args.library.resolve()), Device(args.gpu), []
    for name in args.cases.split(","):
        try:
            rows.append(evaluate(device, probe, name, args.time, args.rewritten))
        except CudaError as error:
            rows.append({"case": name, "exact": False, "failure": f"{name}: {error}", "replaced": []})
            device = Device(args.gpu)
        print(describe(rows[-1]), " ".join(rows[-1]["replaced"]), flush=True)
    if args.report:
        args.report.write_text(json.dumps(rows, indent=1))
    return 0 if all(row["exact"] for row in rows) else 1


if __name__ == "__main__":
    sys.exit(main())
