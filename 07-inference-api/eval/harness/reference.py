"""Matched-runtime reference comparison for separating runtime drift from base model behavior."""

from __future__ import annotations

from typing import Any

from .models import Attribution, Outcome


def compare_reference_outputs(
    asm_tokens: list[int] | None,
    ref_tokens: list[int] | None,
    *,
    runtime_matched: bool,
    reference_name: str | None = None,
) -> dict[str, Any]:
    if not reference_name or ref_tokens is None:
        return {
            "outcome": Outcome.UNAVAILABLE.value,
            "attribution": Attribution.UNRESOLVED_ATTRIBUTION.value,
            "reference_name": reference_name,
            "runtime_matched": False,
            "reason": "no matched reference runtime configured (transformers/torch or llama-server absent on ai.home.arpa)",
        }
    if not runtime_matched:
        return {
            "outcome": Outcome.PARTIAL.value,
            "attribution": Attribution.UNRESOLVED_ATTRIBUTION.value,
            "reference_name": reference_name,
            "runtime_matched": False,
            "reason": "reference runtime quantization/template/decoding does not match ASM; attribution remains unresolved",
        }
    if asm_tokens is None:
        return {
            "outcome": Outcome.PARTIAL.value,
            "attribution": Attribution.UNRESOLVED_ATTRIBUTION.value,
            "reference_name": reference_name,
            "runtime_matched": True,
            "reason": "ASM token IDs missing; enable gated ToolTrace before attribution",
        }
    if asm_tokens == ref_tokens:
        return {
            "outcome": Outcome.PASSED.value,
            "attribution": Attribution.BASE_MODEL_BEHAVIOR.value,
            "reference_name": reference_name,
            "runtime_matched": True,
            "first_divergence_index": None,
            "reason": "ASM greedy token sequence matched the reference runtime identically",
        }
    limit = min(len(asm_tokens), len(ref_tokens))
    diff_idx = next((i for i in range(limit) if asm_tokens[i] != ref_tokens[i]), limit)
    return {
        "outcome": Outcome.FAILED.value,
        "attribution": Attribution.RUNTIME_DRIFT.value,
        "reference_name": reference_name,
        "runtime_matched": True,
        "first_divergence_index": diff_idx,
        "asm_token_id": asm_tokens[diff_idx] if diff_idx < len(asm_tokens) else None,
        "ref_token_id": ref_tokens[diff_idx] if diff_idx < len(ref_tokens) else None,
        "reason": f"ASM diverged from matched reference at token index {diff_idx}",
    }
