"""Compare two Q4 workers for exact prefill continuation and decode tokens.

The prefill-move stage can change which experts sit on the GPU. CPU expert
math is not bit-identical to the GPU path, so the first comparison turns that
CPU prompt path off in both engines. A later normal-path run stops if tokens
differ only because of that existing CPU path.
"""
import argparse
import json
import os
import subprocess
from pathlib import Path

from worker_decode_compare import CONTROL, compare as compare_decode
from worker_decode_compare import read_exact, read_word
from worker_decode_compare import trial as decode_trial
from worker_prefill_compare import GENERATED, measure, request_lengths


class ExactMismatch(ValueError):
    """A compared worker produced different tokens or scores."""


def worker_env(gpu_experts_only):
    env = dict(os.environ, ASM_MOE_V1="1", ASM_MOE_EVICT_V1="1")
    if gpu_experts_only:
        env["ASM_GPU_EXPERTS_ONLY"] = "1"
    else:
        env.pop("ASM_GPU_EXPERTS_ONLY", None)
    return env


def capture_prefill(binary, model, ple, length, gpu_experts_only):
    env = worker_env(gpu_experts_only)
    with subprocess.Popen(
        [str(binary), str(model), str(ple), "Q4D3", "--dual-gpu"],
        env=env,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
    ) as worker:
        try:
            if read_exact(worker, 4) != b"Q4D3":
                raise ValueError("expected Q4D3")
            caps = read_word(worker)
            requests = list(request_lengths(length, 1))
            if not caps & CONTROL or (caps & 0x3FFFFFFF) < requests[-1][0] + GENERATED:
                raise ValueError(f"worker lacks telemetry or context: {caps:#x}")
            return [measure(worker, caps, tokens, cached) for tokens, cached in requests]
        finally:
            worker.terminate()


def compare_prefill(reference, candidate):
    if len(reference) != len(candidate) or not reference:
        raise ExactMismatch("incomplete prefill trial")
    for index, (expected, actual) in enumerate(zip(reference, candidate)):
        if expected["output"] != actual["output"]:
            raise ExactMismatch(
                f"prefill {index} continuation differs: "
                f"{expected['output']} vs {actual['output']}"
            )
        if expected["cached"] != actual["cached"] or expected["length"] != actual["length"]:
            raise ExactMismatch(f"prefill {index} cache boundary differs")


def compare_workers(reference, candidate, model, ple, length, gpu_experts_only):
    reference_prefill = capture_prefill(reference, model, ple, length, gpu_experts_only)
    candidate_prefill = capture_prefill(candidate, model, ple, length, gpu_experts_only)
    compare_prefill(reference_prefill, candidate_prefill)
    previous = os.environ.get("ASM_GPU_EXPERTS_ONLY")
    try:
        if gpu_experts_only:
            os.environ["ASM_GPU_EXPERTS_ONLY"] = "1"
        else:
            os.environ.pop("ASM_GPU_EXPERTS_ONLY", None)
        reference_decode = decode_trial(reference, model, ple)
        candidate_decode = decode_trial(candidate, model, ple)
    finally:
        if previous is None:
            os.environ.pop("ASM_GPU_EXPERTS_ONLY", None)
        else:
            os.environ["ASM_GPU_EXPERTS_ONLY"] = previous
    compare_decode(reference_decode, candidate_decode)
    return {
        "gpu_experts_only": gpu_experts_only,
        "prefill": [
            {"length": row["length"], "cached": row["cached"], "output": row["output"]}
            for row in candidate_prefill
        ],
        "decode": [
            {"cached": row["cached"], "tokens": row["tokens"], "digest": row["digest"]}
            for row in candidate_decode
        ],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("ple", type=Path)
    parser.add_argument("--length", type=int, choices=(4096, 16384, 32768), default=4096)
    parser.add_argument("--gpu-experts-only", action="store_true")
    args = parser.parse_args()
    print(json.dumps(compare_workers(
        args.reference, args.candidate, args.model, args.ple,
        args.length, args.gpu_experts_only,
    )))


if __name__ == "__main__":
    main()
