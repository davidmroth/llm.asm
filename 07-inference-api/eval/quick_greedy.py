#!/usr/bin/env python3
"""Fast 23-task greedy edit check for the fail-fast quality loop.

Thinking stays off, each trial has a short timeout, and a lost required
exact pass stops the remaining tasks. The frozen 23-edit two-way compare
stays the slow last proof.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Callable
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from harness.config import EvalConfigError, default_eval_dir
from harness.models import Outcome, Regime, Task, TrialRecord
from harness.oracle import DEFAULT_PI_IMAGE, run_oracle_single
from harness.runner import TOOL_SCHEMAS, _slice_lines
from harness.safety import check_endpoint_safe
from harness.scorer import score_trial
from harness.storage import RunStore, generate_run_id
from scorecard import ScoreEvent, ScoreSink, default_sink


QUICK_MANIFEST = "quick_manifest.json"
SYSTEM_PROMPT = (
    "You are a precise code editor. Always use the provided tools and "
    "preserve exact indentation, line endings, and generics."
)


class QuickGreedyError(ValueError):
    """Raised when the quick greedy fixtures or baseline fail validation."""


def load_quick_manifest(eval_dir: Path | None = None) -> dict[str, Any]:
    root = eval_dir or default_eval_dir()
    path = root / QUICK_MANIFEST
    if not path.is_file():
        raise QuickGreedyError(f"missing quick manifest: {path}")
    data = json.loads(path.read_text(encoding="utf-8"))
    for key in (
        "benchmark_id",
        "task_file",
        "expected_hashes_file",
        "baseline_file",
        "task_count",
        "budgets",
        "safety",
        "regime",
    ):
        if key not in data:
            raise QuickGreedyError(f"quick manifest missing required key: {key}")
    return data


def apply_reference_edit(content: str, reference_edit: dict[str, Any]) -> str:
    updated = content
    for item in reference_edit.get("edits") or []:
        old_text = item["oldText"]
        if old_text not in updated:
            raise QuickGreedyError(f"reference oldText is missing: {old_text!r}")
        updated = updated.replace(old_text, item["newText"], 1)
    return updated


def load_quick_tasks(eval_dir: Path | None = None, *, verify_hashes: bool = True) -> list[Task]:
    root = eval_dir or default_eval_dir()
    manifest = load_quick_manifest(root)
    payload = json.loads((root / manifest["task_file"]).read_text(encoding="utf-8"))
    raw_tasks = payload.get("tasks")
    if not isinstance(raw_tasks, list):
        raise QuickGreedyError("quick fixture file is missing a tasks list")
    if len(raw_tasks) != int(manifest["task_count"]):
        raise QuickGreedyError(
            f"quick task count mismatch: expected {manifest['task_count']}, got {len(raw_tasks)}"
        )
    hashes = json.loads((root / manifest["expected_hashes_file"]).read_text(encoding="utf-8"))
    tasks: list[Task] = []
    seen: set[str] = set()
    for item in raw_tasks:
        task = _task_from_fixture(item, hashes, verify_hashes=verify_hashes)
        if task.id in seen:
            raise QuickGreedyError(f"duplicate quick task id: {task.id}")
        seen.add(task.id)
        applied = apply_reference_edit(task.input_content, task.reference_edit)
        if applied != task.expected_content:
            raise QuickGreedyError(f"reference edit does not produce expected bytes for {task.id}")
        tasks.append(task)
    return tasks


def _task_from_fixture(item: dict[str, Any], hashes: dict[str, str], *, verify_hashes: bool) -> Task:
    task_id = item["id"]
    expected = item["expected_content"]
    expected_hash = hashes.get(task_id)
    if not expected_hash:
        raise QuickGreedyError(f"missing frozen hash for quick task {task_id}")
    if verify_hashes:
        actual_hash = hashlib.sha256(expected.encode("utf-8")).hexdigest()
        if actual_hash != expected_hash:
            raise QuickGreedyError(
                f"frozen expected hash mismatch for {task_id}: expected {expected_hash}, got {actual_hash}"
            )
    return Task(
        id=task_id,
        cohort=item.get("cohort", "quick"),
        path=item["path"],
        language=item["language"],
        prompt=item["prompt"],
        input_content=item["input_content"],
        expected_content=expected,
        expected_sha256=expected_hash,
        reference_edit=item["reference_edit"],
        functional_checks=item.get("functional_checks", []),
        tags=item.get("tags", []),
        read_window=item.get("read_window"),
        journey=bool(item.get("journey", False)),
    )


def load_baseline(eval_dir: Path | None = None) -> dict[str, Any]:
    root = eval_dir or default_eval_dir()
    manifest = load_quick_manifest(root)
    path = root / manifest["baseline_file"]
    if not path.is_file():
        return {"required_exact": [], "known_misses": []}
    data = json.loads(path.read_text(encoding="utf-8"))
    required = data.get("required_exact") or []
    misses = data.get("known_misses") or []
    if not isinstance(required, list) or not isinstance(misses, list):
        raise QuickGreedyError("quick baseline required_exact and known_misses must be lists")
    return data


def write_baseline(eval_dir: Path, trials: list[TrialRecord], *, run_id: str) -> dict[str, Any]:
    required = [trial.task_id for trial in trials if trial.exact_pass]
    misses = [trial.task_id for trial in trials if not trial.exact_pass]
    payload = {
        "run_id": run_id,
        "required_exact": required,
        "known_misses": misses,
        "exact_pass_count": len(required),
        "task_count": len(trials),
    }
    manifest = load_quick_manifest(eval_dir)
    path = eval_dir / manifest["baseline_file"]
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return payload


def build_chat_payload(
    *,
    task: Task,
    regime: Regime,
    model_id: str,
    conversation_id: str,
    messages: list[dict[str, Any]],
    max_tokens: int,
    enable_thinking: bool,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "model": model_id,
        "conversation_id": conversation_id,
        "messages": messages,
        "tools": TOOL_SCHEMAS,
        "max_tokens": max_tokens,
        "temperature": regime.temperature,
        "top_k": regime.top_k,
        "top_p": regime.top_p,
        "stream": False,
        "enable_thinking": enable_thinking,
    }
    return payload


def initial_messages(task: Task) -> list[dict[str, Any]]:
    snippet = _slice_lines(task.input_content, task.read_window)
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"{task.prompt}\n\nFile `{task.path}`:\n```\n{snippet}```"},
    ]


def post_chat(endpoint: str, payload: dict[str, Any], *, timeout_s: int) -> tuple[dict[str, Any], str | None]:
    headers = {"Content-Type": "application/json"}
    api_key = os.environ.get("ASM_API_KEY") or os.environ.get("API_KEY")
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    url = endpoint.rstrip("/") + "/v1/chat/completions"
    request = Request(url, data=json.dumps(payload).encode("utf-8"), headers=headers, method="POST")
    with urlopen(request, timeout=timeout_s) as response:
        request_id = response.headers.get("x-request-id")
        return json.loads(response.read().decode("utf-8")), request_id


ChatFn = Callable[[str, dict[str, Any], int], tuple[dict[str, Any], str | None]]
OracleFn = Callable[..., Any]


def run_quick_trial(
    *,
    run_id: str,
    eval_dir: Path,
    task: Task,
    regime: Regime,
    target_url: str,
    model_id: str,
    conversation_id: str,
    max_tokens: int,
    timeout_s: int,
    max_tool_rounds: int,
    enable_thinking: bool,
    pi_image: str = DEFAULT_PI_IMAGE,
    oracle_mode: str = "auto",
    chat_fn: ChatFn | None = None,
    oracle_fn: OracleFn | None = None,
) -> TrialRecord:
    send = chat_fn or (lambda endpoint, payload, timeout: post_chat(endpoint, payload, timeout_s=timeout))
    apply_tools = oracle_fn or run_oracle_single
    messages = initial_messages(task)
    started = time.monotonic()
    request_ids: list[str] = []
    prompt_tokens = 0
    cached_tokens = 0
    completion_tokens = 0
    first_attempt_exact = False
    last_oracle = None
    last_error = None
    no_tool_call = False
    http_error = False
    timed_out = False
    attempts = 0
    prior_calls: list[dict[str, Any]] = []

    for attempt in range(1, max_tool_rounds + 1):
        attempts = attempt
        payload = build_chat_payload(
            task=task,
            regime=regime,
            model_id=model_id,
            conversation_id=conversation_id,
            messages=messages,
            max_tokens=max_tokens,
            enable_thinking=enable_thinking,
        )
        try:
            body, request_id = send(target_url, payload, timeout_s)
        except TimeoutError as exc:
            timed_out = True
            last_error = str(exc)
            break
        except (HTTPError, URLError, OSError) as exc:
            http_error = True
            last_error = str(exc)
            break

        if request_id:
            request_ids.append(request_id)
        usage = body.get("usage") or {}
        prompt_tokens += int(usage.get("prompt_tokens") or 0)
        cached_tokens += int((usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0)
        completion_tokens += int(usage.get("completion_tokens") or 0)
        message = ((body.get("choices") or [{}])[0]).get("message") or {}
        tool_calls = message.get("tool_calls") or []
        if not tool_calls:
            no_tool_call = True
            last_error = "model returned no tool_calls"
            break

        prior_calls.extend(_tool_call_payload(call) for call in tool_calls)
        last_oracle = apply_tools(
            {"file_path": task.path, "initial_content": task.input_content, "calls": prior_calls},
            eval_dir=eval_dir,
            pi_image=pi_image,
            mode=oracle_mode,
        )
        exact_now = last_oracle.final_content == task.expected_content and not last_oracle.is_error
        if attempt == 1 and exact_now:
            first_attempt_exact = True
            break
        if exact_now:
            last_error = None
            break
        last_error = _round_feedback(last_oracle)
        if attempt < max_tool_rounds:
            messages.extend(_tool_result_messages(message, tool_calls, last_oracle, attempt))

    return score_trial(
        run_id=run_id,
        task=task,
        regime=regime.name,
        seed=0,
        is_mock=False,
        request_ids=request_ids,
        attempts=attempts,
        first_attempt_exact=first_attempt_exact,
        oracle_result=last_oracle,
        latency_ms=(time.monotonic() - started) * 1000.0,
        prompt_tokens=prompt_tokens,
        cached_tokens=cached_tokens,
        completion_tokens=completion_tokens,
        error_message=last_error,
        no_tool_call=no_tool_call,
        http_error=http_error,
        timed_out=timed_out,
    )


def _tool_call_payload(tool_call: dict[str, Any]) -> dict[str, Any]:
    function = tool_call.get("function") or {}
    raw_args = function.get("arguments")
    arguments = raw_args if isinstance(raw_args, str) else json.dumps(raw_args)
    return {"name": function.get("name", ""), "raw_arguments": arguments}


def _round_feedback(oracle_result: Any) -> str:
    if oracle_result is None:
        return "edited file did not match expected bytes"
    if oracle_result.is_error and oracle_result.error_message:
        return oracle_result.error_message
    if oracle_result.executed_action == "read":
        return oracle_result.output_text or "read completed"
    return oracle_result.error_message or "edited file did not match expected bytes"


def _tool_result_messages(
    message: dict[str, Any],
    tool_calls: list[dict[str, Any]],
    oracle_result: Any,
    attempt: int,
) -> list[dict[str, Any]]:
    feedback = _round_feedback(oracle_result)
    follow_up = [message]
    for call in tool_calls:
        follow_up.append(
            {
                "role": "tool",
                "tool_call_id": call.get("id", f"call_{attempt}"),
                "content": feedback,
            }
        )
    return follow_up


def should_stop_after(trial: TrialRecord, *, fail_fast: bool, required_exact: list[str]) -> bool:
    if not fail_fast or trial.exact_pass:
        return False
    if not required_exact:
        return True
    return trial.task_id in required_exact


def quick_gate_failures(
    trials: list[TrialRecord],
    *,
    expected_trials: int,
    required_exact: list[str],
    stopped_early: bool,
) -> list[str]:
    failures: list[str] = []
    completed_ids = [trial.task_id for trial in trials]
    if len(trials) != expected_trials:
        failures.append(f"completed {len(trials)} trials, expected {expected_trials}")
    exact_ids = {trial.task_id for trial in trials if trial.exact_pass}
    watched = required_exact or [trial.task_id for trial in trials]
    for task_id in watched:
        if task_id not in completed_ids:
            failures.append(f"required task missing: {task_id}")
        elif task_id not in exact_ids:
            label = "lost exact pass" if required_exact else "exact miss"
            failures.append(f"{label}: {task_id}")
    if stopped_early and not failures:
        failures.append("stopped before all 23 tasks finished")
    return failures


def trial_reason(trial: TrialRecord) -> str:
    if trial.exact_pass:
        return "exact match"
    parts = [trial.failure_class.value]
    diff = trial.first_diff or {}
    if diff:
        parts.append(
            f"line {diff.get('line')}: expected {diff.get('expected')} got {diff.get('actual')}"
        )
    elif trial.error_message:
        parts.append(trial.error_message)
    return "; ".join(parts)


def trial_details(trial: TrialRecord, *, group: str | None, known_miss: bool) -> dict[str, Any]:
    details: dict[str, Any] = {
        "failure_class": trial.failure_class.value,
        "attempts": trial.attempts,
        "first_attempt_exact": trial.first_attempt_exact,
        "completion_tokens": trial.completion_tokens,
        "prompt_tokens": trial.prompt_tokens,
        "cached_tokens": trial.cached_tokens,
        "known_miss": known_miss,
    }
    if group:
        details["group"] = group
    diff = trial.first_diff or {}
    if diff:
        details["diff"] = {
            "line": diff.get("line"),
            "expected": diff.get("expected"),
            "actual": diff.get("actual"),
        }
    elif trial.error_message and not trial.exact_pass:
        details["error"] = trial.error_message
    return details


def publish_trial(
    sink: ScoreSink,
    *,
    suite_id: str,
    run_id: str,
    label: str | None = None,
    unique_id: str | None = None,
    group: str | None = None,
    known_miss: bool = False,
    trial: TrialRecord,
    started: bool,
) -> None:
    if started:
        status = "running"
    elif trial.exact_pass:
        status = "passed"
    elif known_miss:
        status = "known_miss"
    else:
        status = "failed"
    sink.publish(
        ScoreEvent(
            suite_id=suite_id,
            run_id=run_id,
            label=label,
            unique_id=unique_id,
            kind="test_started" if started else "test_finished",
            test_id=trial.task_id,
            name=trial.task_id,
            group=group,
            status=status,
            reason=None if started else trial_reason(trial),
            elapsed_ms=None if started else int(trial.latency_ms),
            details={} if started else trial_details(trial, group=group, known_miss=known_miss),
        )
    )


def format_trial_table(trials: list[TrialRecord]) -> str:
    lines = [
        "task_id exact attempts latency_s completion failure",
    ]
    for trial in trials:
        lines.append(
            f"{trial.task_id} {trial.exact_pass} {trial.attempts} "
            f"{trial.latency_ms / 1000.0:.2f} {trial.completion_tokens} {trial.failure_class.value}"
        )
    exact = sum(1 for trial in trials if trial.exact_pass)
    elapsed = sum(trial.latency_ms for trial in trials) / 1000.0
    lines.append(f"exact {exact}/{len(trials)} elapsed_s {elapsed:.1f}")
    return "\n".join(lines)


def run_quick_score(
    *,
    eval_dir: Path,
    out_root: Path,
    target_url: str,
    allow_idle_prod: bool = False,
    fail_fast: bool = True,
    record_baseline: bool = False,
    pi_image: str = DEFAULT_PI_IMAGE,
    oracle_mode: str = "auto",
    chat_fn: ChatFn | None = None,
    oracle_fn: OracleFn | None = None,
    sink: ScoreSink | None = None,
    scorecard_suite_id: str = "quick-greedy",
    scorecard_run_id: str | None = None,
    scorecard_label: str | None = None,
    scorecard_unique_id: str | None = None,
    scorecard_group: str = "quick-greedy",
    emit_suite_events: bool = True,
    expected_total: int | None = None,
) -> dict[str, Any]:
    manifest = load_quick_manifest(eval_dir)
    tasks = load_quick_tasks(eval_dir, verify_hashes=True)
    baseline = load_baseline(eval_dir)
    required_exact = [str(item) for item in baseline.get("required_exact") or []]
    known_misses = {str(item) for item in baseline.get("known_misses") or []}
    budgets = manifest["budgets"]
    regime_cfg = manifest["regime"]
    regime = Regime(
        name=str(regime_cfg["name"]),
        temperature=float(regime_cfg["temperature"]),
        top_k=int(regime_cfg["top_k"]),
        top_p=float(regime_cfg["top_p"]),
        seeds=[int(regime_cfg["seed"])],
    )
    store = RunStore(out_root, run_id=generate_run_id("quick"))
    conversation_id = f"{manifest['safety']['trace_conversation_prefix']}{store.run_id}"
    endpoint = check_endpoint_safe(
        target_url,
        conversation_id,
        manifest["safety"],
        allow_idle_prod=allow_idle_prod,
    )
    if not endpoint.allowed:
        store.write_outcome(endpoint.outcome, endpoint.reason, endpoint.to_dict())
        return {
            "run_id": store.run_id,
            "run_dir": str(store.run_dir),
            "outcome": endpoint.outcome.value,
            "summary": endpoint.reason,
            "failures": [endpoint.reason],
        }

    store.write_meta(
        {
            "mode": "quick-greedy",
            "benchmark_id": manifest["benchmark_id"],
            "model_id": manifest["model_id"],
            "target_url": target_url,
            "enable_thinking": bool(budgets["enable_thinking"]),
            "expected_trials": len(tasks),
        }
    )

    publisher = sink or default_sink()
    event_run_id = scorecard_run_id or store.run_id
    if emit_suite_events:
        publisher.publish(
            ScoreEvent(
                suite_id=scorecard_suite_id,
                run_id=event_run_id,
                label=scorecard_label,
                unique_id=scorecard_unique_id or store.run_id,
                kind="suite_started",
                name="Quick 23 greedy",
                expected_total=expected_total or len(tasks),
            )
        )
    trials: list[TrialRecord] = []
    stopped_early = False
    deadline = time.monotonic() + int(budgets["total_wall_clock_s"])
    for task in tasks:
        if time.monotonic() >= deadline:
            stopped_early = True
            break
        publisher.publish(
            ScoreEvent(
                suite_id=scorecard_suite_id,
                run_id=event_run_id,
                label=scorecard_label,
                unique_id=scorecard_unique_id or store.run_id,
                kind="test_started",
                test_id=task.id,
                name=task.id,
                group=scorecard_group,
                status="running",
            )
        )
        trial = run_quick_trial(
            run_id=store.run_id,
            eval_dir=eval_dir,
            task=task,
            regime=regime,
            target_url=target_url,
            model_id=str(manifest["model_id"]),
            conversation_id=conversation_id,
            max_tokens=int(budgets["max_output_tokens"]),
            timeout_s=int(budgets["per_trial_timeout_s"]),
            max_tool_rounds=int(budgets["max_tool_rounds"]),
            enable_thinking=bool(budgets["enable_thinking"]),
            pi_image=pi_image,
            oracle_mode=oracle_mode,
            chat_fn=chat_fn,
            oracle_fn=oracle_fn,
        )
        store.append_trial(trial)
        trials.append(trial)
        is_known_miss = (not trial.exact_pass) and (trial.task_id in known_misses)
        publish_trial(
            publisher,
            suite_id=scorecard_suite_id,
            run_id=event_run_id,
            label=scorecard_label,
            unique_id=scorecard_unique_id or store.run_id,
            group=scorecard_group,
            known_miss=is_known_miss,
            trial=trial,
            started=False,
        )
        if should_stop_after(trial, fail_fast=fail_fast, required_exact=required_exact):
            stopped_early = True
            break

    if record_baseline:
        baseline = write_baseline(eval_dir, trials, run_id=store.run_id)
        required_exact = [str(item) for item in baseline.get("required_exact") or []]

    failures = quick_gate_failures(
        trials,
        expected_trials=len(tasks),
        required_exact=required_exact,
        stopped_early=stopped_early,
    )
    exact = sum(1 for trial in trials if trial.exact_pass)
    elapsed = sum(trial.latency_ms for trial in trials) / 1000.0
    summary = (
        f"quick greedy {exact}/{len(trials)} exact, elapsed {elapsed:.1f}s, "
        f"thinking off, fail_fast={fail_fast}"
    )
    outcome = Outcome.FAILED if failures else Outcome.PASSED
    details = {
        "failures": failures,
        "stopped_early": stopped_early,
        "exact_pass_count": exact,
        "completed_trials": len(trials),
        "elapsed_s": round(elapsed, 2),
        "baseline_required": required_exact,
        "table": format_trial_table(trials),
    }
    store.write_outcome(outcome, summary, details)
    if emit_suite_events:
        publisher.publish(
            ScoreEvent(
                suite_id=scorecard_suite_id,
                run_id=event_run_id,
                label=scorecard_label,
                unique_id=scorecard_unique_id or store.run_id,
                kind="suite_finished",
                status="failed" if failures else "passed",
                reason="; ".join(failures) if failures else summary,
                elapsed_ms=int(elapsed * 1000),
            )
        )
    return {
        "run_id": store.run_id,
        "run_dir": str(store.run_dir),
        "outcome": outcome.value,
        "summary": summary,
        "failures": failures,
        "details": details,
        "trials": [trial.to_dict() for trial in trials],
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--eval-dir", type=Path, default=default_eval_dir())
    parser.add_argument("--out-dir", type=Path, default=Path("/tmp/asm-eval-runs"))
    parser.add_argument("--target", required=True)
    parser.add_argument("--allow-idle-prod", action="store_true")
    parser.add_argument("--fail-fast", action="store_true", default=True)
    parser.add_argument("--no-fail-fast", action="store_false", dest="fail_fast")
    parser.add_argument("--record-baseline", action="store_true")
    parser.add_argument("--oracle-mode", choices=("auto", "docker", "node"), default="auto")
    parser.add_argument("--suite-id", default="quick-greedy")
    parser.add_argument("--run-id")
    parser.add_argument("--label")
    parser.add_argument("--unique-id")
    parser.add_argument("--group", default="quick-greedy")
    parser.add_argument("--no-suite-events", action="store_true")
    parser.add_argument("--expected-total", type=int)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    fail_fast = False if args.record_baseline else args.fail_fast
    try:
        result = run_quick_score(
            eval_dir=args.eval_dir,
            out_root=args.out_dir,
            target_url=args.target,
            allow_idle_prod=args.allow_idle_prod,
            fail_fast=fail_fast,
            record_baseline=args.record_baseline,
            oracle_mode=args.oracle_mode,
            scorecard_suite_id=args.suite_id,
            scorecard_run_id=args.run_id,
            scorecard_label=args.label,
            scorecard_unique_id=args.unique_id,
            scorecard_group=args.group,
            emit_suite_events=not args.no_suite_events,
            expected_total=args.expected_total,
        )
    except (QuickGreedyError, EvalConfigError) as exc:
        print(str(exc), file=sys.stderr)
        return 2
    details = result.get("details") or {}
    print(details["table"] if details.get("table") else result["summary"])
    print(result["summary"])
    for item in result.get("failures") or []:
        print(item)
    return 0 if result["outcome"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
