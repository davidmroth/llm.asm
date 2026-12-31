"""Compare one candidate worker against a recorded exact prefill baseline."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from record_prefill_baseline import capture_path, metrics_only, tokens_only
from worker_decode_compare import compare as compare_decode
from worker_prefill_exact_compare import ExactMismatch, compare_prefill


def compare_saved(reference, candidate):
    compare_prefill(reference["prefill"], candidate["prefill"])
    compare_decode(reference["decode"], candidate["decode"])


def compare_candidate(binary, model, ple, baseline):
    gpu_capture = capture_path(binary, model, ple, baseline["length"], True)
    gpu_tokens = tokens_only(gpu_capture)
    compare_saved(baseline["gpu_experts_only"], gpu_tokens)
    normal_capture = capture_path(binary, model, ple, baseline["length"], False)
    normal_tokens = tokens_only(normal_capture)
    cpu_path_differs = False
    cpu_path_reason = None
    try:
        compare_saved(baseline["normal"], normal_tokens)
    except (ExactMismatch, ValueError) as error:
        cpu_path_differs = True
        cpu_path_reason = str(error)
    return {
        "gpu_experts_only_exact": True,
        "cpu_path_differs": cpu_path_differs,
        "cpu_path_reason": cpu_path_reason,
        "gpu_experts_only": gpu_tokens,
        "normal": normal_tokens,
        "gpu_experts_only_metrics": metrics_only(gpu_capture["prefill"]),
        "normal_metrics": metrics_only(normal_capture["prefill"]),
        "baseline_gpu_experts_only_metrics": baseline.get("gpu_experts_only_metrics"),
        "baseline_normal_metrics": baseline.get("normal_metrics"),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("ple", type=Path)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    baseline = json.loads(args.baseline.read_text())
    result = compare_candidate(args.binary, args.model, args.ple, baseline)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({
        "gpu_experts_only_exact": result["gpu_experts_only_exact"],
        "cpu_path_differs": result["cpu_path_differs"],
        "cpu_path_reason": result["cpu_path_reason"],
        "gpu_experts_only": result["gpu_experts_only"],
        "gpu_experts_only_metrics": result["gpu_experts_only_metrics"],
        "normal_metrics": result["normal_metrics"],
        "baseline_gpu_experts_only_metrics": result["baseline_gpu_experts_only_metrics"],
        "baseline_normal_metrics": result["baseline_normal_metrics"],
    }, indent=2))
    if result["cpu_path_differs"]:
        print("LOCKED_RAM_CPU_PATH_DIFFERS")
        raise SystemExit(2)
    print("LOCKED_RAM_EXACT_PASS")


if __name__ == "__main__":
    main()
