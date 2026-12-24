"""Retry feedback for greedy edit trials."""

from __future__ import annotations

from typing import Any

MISMATCH = "edited file did not match expected bytes"


def round_feedback(
    oracle_result: Any,
    *,
    task_path: str,
    initial_content: str,
) -> str:
    """Return the tool result the model should see after a missed round."""
    if oracle_result is None:
        return MISMATCH
    if oracle_result.is_error and oracle_result.error_message:
        return oracle_result.error_message
    if oracle_result.executed_action == "read":
        return oracle_result.output_text or "read completed"
    if oracle_result.final_content == initial_content:
        return f"the file is unchanged at {task_path}; {MISMATCH}"
    return oracle_result.error_message or MISMATCH
