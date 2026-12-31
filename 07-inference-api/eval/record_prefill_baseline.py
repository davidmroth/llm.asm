"""Record exact Q4 prefill and decode tokens from one worker.

The prefill-move stage first compares with the CPU prompt path switched off.
This recorder stores that GPU-experts-only baseline, repeats it, then stores
the normal path so a later candidate can be checked against the same tokens.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from worker_decode_compare import compare as compare_decode
from worker_decode_compare import trial as decode_trial
from worker_prefill_exact_compare import ExactMismatch, capture_prefill, compare_prefill


def capture_decode(binary, model, ple, gpu_experts_only):
    previous = os.environ.get("ASM_GPU_EXPERTS_ONLY")
    try:
        if gpu_experts_only:
            os.environ["ASM_GPU_EXPERTS_ONLY"] = "1"
        else:
            os.environ.pop("ASM_GPU_EXPERTS_ONLY", None)
        return decode_trial(binary, model, ple)
    finally:
        if previous is None:
            os.environ.pop("ASM_GPU_EXPERTS_ONLY", None)
        else:
            os.environ["ASM_GPU_EXPERTS_ONLY"] = previous


def capture_path(binary, model, ple, length, gpu_experts_only):
    return {
        "gpu_experts_only": gpu_experts_only,
        "prefill": capture_prefill(binary, model, ple, length, gpu_experts_only),
        "decode": capture_decode(binary, model, ple, gpu_experts_only),
    }


def tokens_only(capture):
    return {
        "prefill": [
            {"length": row["length"], "cached": row["cached"], "output": row["output"]}
            for row in capture["prefill"]
        ],
        "decode": [
            {"cached": row["cached"], "tokens": row["tokens"], "digest": row["digest"]}
            for row in capture["decode"]
        ],
    }


def metrics_only(rows):
    return [
        {
            "length": row["length"],
            "cached": row["cached"],
            "tok_s": row["tok_s"],
            "uploads": row["uploads"],
            "upload_bytes": row["upload_bytes"],
            "hit_rate": row["hit_rate"],
            "seconds": row["seconds"],
        }
        for row in rows
    ]


def compare_captures(reference, candidate):
    compare_prefill(reference["prefill"], candidate["prefill"])
    compare_decode(reference["decode"], candidate["decode"])


def record_baseline(binary, model, ple, length):
    first = capture_path(binary, model, ple, length, True)
    second = capture_path(binary, model, ple, length, True)
    compare_captures(first, second)
    normal = capture_path(binary, model, ple, length, False)
    cpu_path_differs = False
    cpu_path_reason = None
    try:
        compare_captures(first, normal)
    except (ExactMismatch, ValueError) as error:
        cpu_path_differs = True
        cpu_path_reason = str(error)
    return {
        "length": length,
        "repeat_exact": True,
        "cpu_path_differs": cpu_path_differs,
        "cpu_path_reason": cpu_path_reason,
        "gpu_experts_only": tokens_only(first),
        "normal": tokens_only(normal),
        "gpu_experts_only_metrics": metrics_only(first["prefill"]),
        "normal_metrics": metrics_only(normal["prefill"]),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("ple", type=Path)
    parser.add_argument("--length", type=int, choices=(4096, 16384, 32768), default=4096)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = record_baseline(args.binary, args.model, args.ple, args.length)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({
        "repeat_exact": result["repeat_exact"],
        "cpu_path_differs": result["cpu_path_differs"],
        "cpu_path_reason": result["cpu_path_reason"],
        "gpu_experts_only": result["gpu_experts_only"],
        "gpu_experts_only_metrics": result["gpu_experts_only_metrics"],
        "normal_metrics": result["normal_metrics"],
    }, indent=2))
    print("PREFILL_BASELINE_RECORDED")


if __name__ == "__main__":
    main()
