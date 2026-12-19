"""Handoff suite: verify valid, fragmented, corrected, and mutated tool calls through unchanged isolated Pi."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

from .models import FailureClass, Mutation, Task
from .oracle import run_oracle_batch
from .scorer import compare_exact_bytes, score_trial


def _add_leading_space(text: str, spaces: int = 1) -> str:
    prefix = " " * spaces
    return "\n".join((prefix + line if line else line) for line in text.split("\n"))


def _remove_leading_space(text: str) -> str:
    lines = []
    for line in text.split("\n"):
        if line.startswith(" "):
            lines.append(line[1:])
        else:
            lines.append(line)
    return "\n".join(lines)


def _find_task(tasks: list[Task], task_id: str) -> Task:
    for task in tasks:
        if task.id == task_id:
            return task
    raise ValueError(f"required fixture task missing: {task_id}")


def run_handoff_suite(
    tasks: list[Task],
    mutations: list[Mutation],
    *,
    eval_dir: Path,
    pi_image: str = "mobilecode-pi:local",
    oracle_mode: str = "auto",
) -> dict[str, Any]:
    """Run all valid fixture reference edits, read-to-edit journeys, and fault mutations through isolated Pi."""
    valid_requests: list[dict[str, Any]] = []
    for task in tasks:
        calls: list[dict[str, Any]] = []
        if task.journey and task.read_window:
            calls.append({"name": "read", "arguments": {"path": task.path, **task.read_window}})
        calls.append({"name": "edit", "arguments": task.reference_edit})
        valid_requests.append(
            {
                "file_path": task.path,
                "initial_content": task.input_content,
                "calls": calls,
            }
        )

    valid_results = run_oracle_batch(
        valid_requests,
        eval_dir=eval_dir,
        pi_image=pi_image,
        mode=oracle_mode,
    )

    valid_checks = []
    for task, res in zip(tasks, valid_results):
        exact = compare_exact_bytes(res.final_content, task.expected_content)
        valid_checks.append(
            {
                "task_id": task.id,
                "cohort": task.cohort,
                "passed": bool(res.ok and exact and not res.is_error),
                "exact_bytes": exact,
                "executed_action": res.executed_action,
                "error": res.error_message,
            }
        )

    # Fault mutations executed against isolated Pi oracle (ASM parse-layer mutations are also asserted in Rust tests).
    inc1 = _find_task(tasks, "inc-01-indent-6to7")
    tabs = _find_task(tasks, "var-tabs")
    crlf = _find_task(tasks, "var-crlf")

    def mutate_edit(task: Task, fn: Any) -> dict[str, Any]:
        payload = copy.deepcopy(task.reference_edit)
        for hunk in payload["edits"]:
            hunk["oldText"] = fn(hunk["oldText"])
        return payload

    pi_mutation_specs: list[tuple[str, Task, list[dict[str, Any]], set[FailureClass]]] = [
        (
            "plus_one_space",
            inc1,
            [{"name": "edit", "arguments": mutate_edit(inc1, lambda s: _add_leading_space(s, 1))}],
            {FailureClass.WHITESPACE_INDENT_MISMATCH},
        ),
        (
            "minus_one_space",
            inc1,
            [{"name": "edit", "arguments": mutate_edit(inc1, _remove_leading_space)}],
            {FailureClass.WHITESPACE_INDENT_MISMATCH},
        ),
        (
            "tab_to_spaces",
            tabs,
            [{"name": "edit", "arguments": mutate_edit(tabs, lambda s: s.replace("\t", "  "))}],
            {FailureClass.WHITESPACE_INDENT_MISMATCH},
        ),
        (
            "crlf_to_lf",
            crlf,
            [
                {
                    "name": "write",
                    "arguments": {
                        "path": crlf.path,
                        "content": crlf.expected_content.replace("\r\n", "\n"),
                    },
                }
            ],
            {FailureClass.LINE_ENDING_MISMATCH},
        ),
        (
            "drop_trailing_newline",
            inc1,
            [{"name": "write", "arguments": {"path": inc1.path, "content": inc1.expected_content.rstrip("\n")}}],
            {FailureClass.EXACT_COPY_MISMATCH},
        ),
        (
            "stringified_edits_array",
            inc1,
            [{"name": "edit", "arguments": {"path": inc1.path, "edits": json.dumps(inc1.reference_edit["edits"])}}],
            {FailureClass.SCHEMA_TYPE_ERROR},
        ),
        (
            "wrong_path",
            inc1,
            [{"name": "edit", "arguments": {"path": "src/sim/DoesNotExist.ts", "edits": inc1.reference_edit["edits"]}}],
            {FailureClass.WRONG_PATH, FailureClass.TOOL_EXECUTION_ERROR},
        ),
        (
            "truncated_json_raw_args",
            inc1,
            [{"name": "write", "raw_arguments": '{"path":"src/sim/Flee.ts","content":"export class Flee implements MotorProgram<\\"'}],
            {FailureClass.INCOMPLETE_TOOL_JSON},
        ),
    ]

    mut_results = run_oracle_batch(
        [
            {"file_path": task.path, "initial_content": task.input_content, "calls": calls}
            for _, task, calls, _ in pi_mutation_specs
        ],
        eval_dir=eval_dir,
        pi_image=pi_image,
        mode=oracle_mode,
    )

    mutation_checks = []
    for (mut_id, task, _, expected_classes), res in zip(pi_mutation_specs, mut_results):
        trial = score_trial(
            run_id="handoff-ci",
            task=task,
            regime="deterministic",
            seed=0,
            is_mock=True,
            request_ids=[f"mut:{mut_id}"],
            attempts=1,
            first_attempt_exact=False,
            oracle_result=res,
            latency_ms=0.0,
        )
        detected = (not trial.exact_pass) and (trial.failure_class in expected_classes)
        mutation_checks.append(
            {
                "mutation_id": mut_id,
                "detected": detected,
                "exact_pass": trial.exact_pass,
                "failure_class": trial.failure_class.value,
                "expected_classes": sorted(c.value for c in expected_classes),
                "error": trial.error_message,
            }
        )

    valid_passed = sum(1 for c in valid_checks if c["passed"])
    mut_detected = sum(1 for c in mutation_checks if c["detected"])
    declared_asm_only = [m.id for m in mutations if m.layer == "asm_parse_calls"]
    return {
        "valid_total": len(valid_checks),
        "valid_passed": valid_passed,
        "valid_parity_rate": round(valid_passed / len(valid_checks), 4) if valid_checks else 0.0,
        "mutations_total": len(mutation_checks),
        "mutations_detected": mut_detected,
        "mutation_detection_rate": round(mut_detected / len(mutation_checks), 4) if mutation_checks else 0.0,
        "asm_rust_layer_mutations": declared_asm_only,
        "passed": valid_passed == len(valid_checks) and mut_detected == len(mutation_checks),
        "valid_checks": valid_checks,
        "mutation_checks": mutation_checks,
    }
