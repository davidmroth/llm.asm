"""Orchestrator for ASM Flash Next ci, score, diagnose, and compare runs."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from .config import (
    default_eval_dir,
    load_budget,
    load_manifest,
    load_mutations,
    load_regimes,
    load_tasks,
)
from .calls import oracle_call, recorded_call
from .feedback import round_feedback
from .handoff import run_handoff_suite
from .models import Outcome, Regime, RunMode, Task, TrialRecord
from .oracle import DEFAULT_PI_IMAGE, run_oracle_single
from .reference import compare_reference_outputs
from .safety import check_endpoint_safe, check_workspace_safe, probe_gpu_headroom
from .scorer import (
    aggregate_scorecard,
    compare_scorecards,
    render_markdown,
    score_trial,
)
from .stateful import blocked_stateful_report
from .storage import RunStore
from .worker_parity import run_mock_worker_protocol_checks
from scorecard import ScoreEvent, default_sink, test_description, test_title


TOOL_SCHEMAS = [
    {
        "type": "function",
        "function": {
            "name": "read",
            "description": "Read a file or line slice from disk.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "offset": {"type": "integer"},
                    "limit": {"type": "integer"},
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "edit",
            "description": "Edit an existing file using exact oldText/newText replacements.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "edits": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "oldText": {"type": "string"},
                                "newText": {"type": "string"},
                            },
                            "required": ["oldText", "newText"],
                        },
                    },
                },
                "required": ["path", "edits"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write",
            "description": "Write full contents to a file.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "content": {"type": "string"},
                },
                "required": ["path", "content"],
            },
        },
    },
]


def _slice_lines(content: str, window: dict[str, int] | None) -> str:
    if not window:
        return content
    offset = max(1, int(window.get("offset", 1)))
    limit = int(window.get("limit", 200))
    lines = content.splitlines(keepends=True)
    return "".join(lines[offset - 1 : offset - 1 + limit])


def _post_chat(
    endpoint: str,
    payload: dict[str, Any],
    *,
    timeout_s: int,
    api_key: str | None = None,
) -> tuple[dict[str, Any], str | None]:
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    url = endpoint.rstrip("/") + "/v1/chat/completions"
    req = Request(url, data=json.dumps(payload).encode("utf-8"), headers=headers, method="POST")
    with urlopen(req, timeout=timeout_s) as resp:
        req_id = resp.headers.get("x-request-id")
        return json.loads(resp.read().decode("utf-8")), req_id


def _run_live_trial(
    *,
    store: RunStore,
    eval_dir: Path,
    task: Task,
    regime: Regime,
    seed: int,
    target_url: str,
    model_id: str,
    conversation_id: str,
    max_tokens: int,
    timeout_s: int,
    max_recovery_attempts: int,
    pi_image: str,
    oracle_mode: str,
    is_mock: bool,
) -> TrialRecord:
    api_key = os.environ.get("ASM_API_KEY") or os.environ.get("API_KEY")
    snippet = _slice_lines(task.input_content, task.read_window)
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": "You are a precise code editor. Always use the provided tools and preserve exact indentation, line endings, and generics."},
        {"role": "user", "content": f"{task.prompt}\n\nFile `{task.path}`:\n```\n{snippet}```"},
    ]
    t0 = time.monotonic()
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
    saved_calls: list[dict[str, Any]] = []

    for attempt in range(1, max_recovery_attempts + 2):
        attempts = attempt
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
        }
        if regime.temperature > 0:
            payload["seed"] = seed
        try:
            body, req_id = _post_chat(target_url, payload, timeout_s=timeout_s, api_key=api_key)
        except TimeoutError as exc:
            timed_out = True
            last_error = str(exc)
            break
        except (HTTPError, URLError, OSError) as exc:
            http_error = True
            last_error = str(exc)
            break

        if req_id:
            request_ids.append(req_id)
        usage = body.get("usage") or {}
        prompt_tokens += int(usage.get("prompt_tokens") or 0)
        cached_tokens += int((usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0)
        completion_tokens += int(usage.get("completion_tokens") or 0)
        msg = ((body.get("choices") or [{}])[0]).get("message") or {}
        tool_calls = msg.get("tool_calls") or []
        if not tool_calls:
            no_tool_call = True
            last_error = "model returned no tool_calls"
            break

        batch_calls = [oracle_call(tc) for tc in tool_calls]
        saved_calls.extend(recorded_call(tc) for tc in tool_calls)
        prior_calls.extend(batch_calls)
        last_oracle = run_oracle_single(
            {"file_path": task.path, "initial_content": task.input_content, "calls": prior_calls},
            eval_dir=eval_dir,
            pi_image=pi_image,
            mode=oracle_mode,
        )
        exact_now = last_oracle.final_content == task.expected_content and not last_oracle.is_error
        if attempt == 1 and exact_now:
            first_attempt_exact = True
            last_error = None
            break
        if exact_now:
            last_error = None
            break
        last_error = round_feedback(
            last_oracle,
            task_path=task.path,
            initial_content=task.input_content,
        )
        if attempt <= max_recovery_attempts:
            messages.append(msg)
            for tc in tool_calls:
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc.get("id", f"call_{attempt}"),
                        "content": last_error,
                    }
                )

    elapsed_ms = (time.monotonic() - t0) * 1000.0
    return score_trial(
        run_id=store.run_id,
        task=task,
        regime=regime.name,
        seed=seed,
        is_mock=is_mock,
        request_ids=request_ids,
        attempts=attempts,
        first_attempt_exact=first_attempt_exact,
        oracle_result=last_oracle,
        latency_ms=elapsed_ms,
        prompt_tokens=prompt_tokens,
        cached_tokens=cached_tokens,
        completion_tokens=completion_tokens,
        error_message=last_error,
        no_tool_call=no_tool_call,
        http_error=http_error,
        timed_out=timed_out,
        tool_calls=saved_calls,
    )


def run_ci(
    *,
    eval_dir: Path,
    out_root: Path,
    pi_image: str = DEFAULT_PI_IMAGE,
    oracle_mode: str = "auto",
) -> dict[str, Any]:
    manifest = load_manifest(eval_dir)
    tasks = load_tasks(manifest, eval_dir, verify_hashes=True)
    mutations = load_mutations(manifest, eval_dir)
    store = RunStore(out_root, run_id=None)
    store.write_meta({"mode": RunMode.CI.value, "benchmark_id": manifest["benchmark_id"], "is_mock": True})

    handoff = run_handoff_suite(tasks, mutations, eval_dir=eval_dir, pi_image=pi_image, oracle_mode=oracle_mode)
    worker_mock = run_mock_worker_protocol_checks()
    reference = compare_reference_outputs(None, None, runtime_matched=False, reference_name=None)
    passed = bool(handoff["passed"] and worker_mock["passed"])
    outcome = Outcome.PASSED if passed else Outcome.FAILED
    summary = (
        f"CI handoff {handoff['valid_passed']}/{handoff['valid_total']} valid, "
        f"{handoff['mutations_detected']}/{handoff['mutations_total']} mutations detected; "
        f"mocked worker {worker_mock['checks_passed']}/{worker_mock['checks_total']} passed"
    )
    details = {
        "handoff": handoff,
        "worker_mock_protocol": worker_mock,
        "reference": reference,
    }
    store.write_outcome(outcome, summary, details)
    return {"run_id": store.run_id, "run_dir": str(store.run_dir), "outcome": outcome.value, "summary": summary, "details": details}


def start_scorecard_suite(
    suite_id: str | None,
    run_id: str,
    label: str | None,
    unique_id: str | None,
    *,
    expected_total: int,
) -> None:
    if not suite_id:
        return
    default_sink().publish(
        ScoreEvent(
            suite_id=suite_id,
            run_id=run_id,
            label=label,
            unique_id=unique_id,
            kind="suite_started",
            name="Greedy 23",
            expected_total=expected_total,
        )
    )


def finish_scorecard_suite(
    suite_id: str | None,
    run_id: str,
    label: str | None,
    unique_id: str | None,
    *,
    status: str,
    reason: str,
) -> None:
    if not suite_id:
        return
    default_sink().publish(
        ScoreEvent(
            suite_id=suite_id,
            run_id=run_id,
            label=label,
            unique_id=unique_id,
            kind="suite_finished",
            status=status,
            reason=reason,
        )
    )


def publish_scorecard_task(
    suite_id: str | None,
    run_id: str,
    label: str | None,
    unique_id: str | None,
    task: Task,
    *,
    started: bool,
    trial: TrialRecord | None = None,
) -> None:
    if not suite_id:
        return
    if started:
        status = "running"
        reason = None
        elapsed_ms = None
    elif trial is not None and trial.exact_pass:
        status = "passed"
        reason = "passed"
        elapsed_ms = int(trial.latency_ms)
    else:
        status = "failed"
        reason = trial.failure_class.value if trial is not None else "failed"
        elapsed_ms = int(trial.latency_ms) if trial is not None else None
    default_sink().publish(
        ScoreEvent(
            suite_id=suite_id,
            run_id=run_id,
            label=label,
            unique_id=unique_id,
            kind="test_started" if started else "test_finished",
            test_id=task.id,
            name=test_title(task.id),
            description=test_description(task.id),
            group=task.cohort,
            status=status,
            reason=reason,
            elapsed_ms=elapsed_ms,
        )
    )


def run_score(
    *,
    eval_dir: Path,
    out_root: Path,
    target_url: str,
    model_id: str | None = None,
    cohort_filter: list[str] | None = None,
    regime_filter: list[str] | None = None,
    max_trials: int | None = None,
    allow_idle_prod: bool = False,
    allow_mock: bool = False,
    gpu_host: str | None = None,
    ssh_user: str = "bot",
    ssh_key: str = "/home/davidroth/.ssh/id_rsa",
    resume_run_id: str | None = None,
    pi_image: str = DEFAULT_PI_IMAGE,
    oracle_mode: str = "auto",
    scorecard_suite_id: str | None = None,
    scorecard_run_id: str | None = None,
    scorecard_label: str | None = None,
    scorecard_unique_id: str | None = None,
) -> dict[str, Any]:
    manifest = load_manifest(eval_dir)
    tasks = load_tasks(manifest, eval_dir, cohort_filter=cohort_filter, verify_hashes=True)
    regimes = load_regimes(manifest, regime_filter=regime_filter)
    budget = load_budget(manifest)
    selected_model = model_id or manifest["pinned_runtime"]["model_id"]
    store = RunStore(out_root, run_id=resume_run_id)
    conversation_id = f"{manifest['safety']['trace_conversation_prefix']}{store.run_id}"

    plan: list[tuple[Task, Regime, int]] = [
        (task, regime, seed)
        for regime in regimes
        for seed in regime.seeds
        for task in tasks
    ]
    cap = min(budget.max_trials_per_run, max_trials) if max_trials is not None else budget.max_trials_per_run
    plan = plan[:cap]

    store.write_meta(
        {
            "mode": RunMode.SCORE.value,
            "benchmark_id": manifest["benchmark_id"],
            "model_id": selected_model,
            "target_url": target_url,
            "conversation_id": conversation_id,
            "expected_trials": len(plan),
            "is_mock": allow_mock,
        }
    )

    with store.disposable_workspace() as ws:
        ws_check = check_workspace_safe(ws)
        if not ws_check.allowed:
            store.write_outcome(ws_check.outcome, ws_check.reason, ws_check.to_dict())
            return {"run_id": store.run_id, "run_dir": str(store.run_dir), "outcome": ws_check.outcome.value, "summary": ws_check.reason}

        ep_check = check_endpoint_safe(
            target_url,
            conversation_id,
            manifest["safety"],
            allow_idle_prod=allow_idle_prod,
            allow_mock=allow_mock,
        )
        if not ep_check.allowed:
            card = aggregate_scorecard(
                run_id=store.run_id,
                mode=RunMode.SCORE.value,
                model_id=selected_model,
                trials=[],
                expected_trials=len(plan),
                is_mock=allow_mock,
            )
            store.write_scorecard(card, render_markdown(card))
            store.write_outcome(ep_check.outcome, ep_check.reason, ep_check.to_dict())
            finish_scorecard_suite(
                scorecard_suite_id,
                scorecard_run_id or store.run_id,
                scorecard_label,
                scorecard_unique_id,
                status="failed",
                reason=ep_check.reason,
            )
            return {"run_id": store.run_id, "run_dir": str(store.run_dir), "outcome": ep_check.outcome.value, "summary": ep_check.reason, "scorecard": card.to_dict()}

        if gpu_host and not allow_idle_prod and not allow_mock:
            gpu_check = probe_gpu_headroom(
                gpu_host,
                ssh_user,
                ssh_key,
                int(manifest["safety"]["min_free_gpu_mib_per_device"]),
            )
            if not gpu_check.allowed:
                card = aggregate_scorecard(
                    run_id=store.run_id,
                    mode=RunMode.SCORE.value,
                    model_id=selected_model,
                    trials=[],
                    expected_trials=len(plan),
                    is_mock=allow_mock,
                )
                store.write_scorecard(card, render_markdown(card))
                store.write_outcome(gpu_check.outcome, gpu_check.reason, gpu_check.to_dict())
                return {"run_id": store.run_id, "run_dir": str(store.run_dir), "outcome": gpu_check.outcome.value, "summary": gpu_check.reason, "scorecard": card.to_dict()}

        start_scorecard_suite(
            scorecard_suite_id,
            scorecard_run_id or store.run_id,
            scorecard_label,
            scorecard_unique_id,
            expected_total=len(plan),
        )
        done = store.completed_keys()
        deadline = time.monotonic() + budget.total_wall_clock_s
        for task, regime, seed in plan:
            if (task.id, regime.name, seed) in done:
                continue
            if time.monotonic() >= deadline:
                break
            publish_scorecard_task(
                scorecard_suite_id,
                scorecard_run_id or store.run_id,
                scorecard_label,
                scorecard_unique_id,
                task,
                started=True,
            )
            trial = _run_live_trial(
                store=store,
                eval_dir=eval_dir,
                task=task,
                regime=regime,
                seed=seed,
                target_url=target_url,
                model_id=selected_model,
                conversation_id=conversation_id,
                max_tokens=budget.max_output_tokens,
                timeout_s=budget.per_trial_timeout_s,
                max_recovery_attempts=budget.max_recovery_attempts,
                pi_image=pi_image,
                oracle_mode=oracle_mode,
                is_mock=allow_mock,
            )
            store.append_trial(trial)
            publish_scorecard_task(
                scorecard_suite_id,
                scorecard_run_id or store.run_id,
                scorecard_label,
                scorecard_unique_id,
                task,
                started=False,
                trial=trial,
            )

    trials = store.load_trials()
    card = aggregate_scorecard(
        run_id=store.run_id,
        mode=RunMode.SCORE.value,
        model_id=selected_model,
        trials=trials,
        expected_trials=len(plan),
        is_mock=allow_mock,
    )
    store.write_scorecard(card, render_markdown(card))
    summary = f"completed {card.completed_trials}/{card.expected_trials} trials, exact_pass={card.exact_pass_count}"
    store.write_outcome(card.outcome, summary, {"scorecard_path": str(store.scorecard_json_path)})
    finish_scorecard_suite(
        scorecard_suite_id,
        scorecard_run_id or store.run_id,
        scorecard_label,
        scorecard_unique_id,
        status="passed" if card.outcome == Outcome.PASSED else "failed",
        reason=summary,
    )
    return {"run_id": store.run_id, "run_dir": str(store.run_dir), "outcome": card.outcome.value, "summary": summary, "scorecard": card.to_dict()}


def run_diagnose(
    *,
    eval_dir: Path,
    out_root: Path,
    gpu_host: str | None = None,
    ssh_user: str = "bot",
    ssh_key: str = "/home/davidroth/.ssh/id_rsa",
) -> dict[str, Any]:
    manifest = load_manifest(eval_dir)
    store = RunStore(out_root, run_id=None)
    worker_mock = run_mock_worker_protocol_checks()
    reference = compare_reference_outputs(None, None, runtime_matched=False, reference_name=None)
    gpu_result = None
    stateful_report = None
    if gpu_host:
        gpu_result = probe_gpu_headroom(
            gpu_host,
            ssh_user,
            ssh_key,
            int(manifest["safety"]["min_free_gpu_mib_per_device"]),
        )
        if not gpu_result.allowed:
            stateful_report = blocked_stateful_report(gpu_result)
    outcome = Outcome.BLOCKED if (gpu_result is not None and not gpu_result.allowed) else Outcome.PASSED
    summary = (
        gpu_result.reason
        if gpu_result is not None and not gpu_result.allowed
        else "mocked worker diagnostics passed; GPU diagnostics require an isolated GPU window"
    )
    details = {
        "worker_mock_protocol": worker_mock,
        "gpu_probe": gpu_result.to_dict() if gpu_result else None,
        "stateful": stateful_report,
        "reference": reference,
    }
    store.write_outcome(outcome, summary, details)
    return {"run_id": store.run_id, "run_dir": str(store.run_dir), "outcome": outcome.value, "summary": summary, "details": details}


def run_compare(
    *,
    baseline_dir: Path,
    candidate_dir: Path,
    out_root: Path,
) -> dict[str, Any]:
    base_store = RunStore(baseline_dir.parent, run_id=baseline_dir.name)
    cand_store = RunStore(candidate_dir.parent, run_id=candidate_dir.name)
    store = RunStore(out_root, run_id=None)
    diff = compare_scorecards(base_store.load_trials(), cand_store.load_trials())
    summary = f"paired {diff['paired_trials']} trials, delta_exact_rate={diff['delta_exact_rate']}, wins={len(diff['wins'])}, losses={len(diff['losses'])}"
    outcome = Outcome.FAILED if diff["heldout_regressions"] else Outcome.PASSED
    store.write_outcome(outcome, summary, diff)
    return {"run_id": store.run_id, "run_dir": str(store.run_dir), "outcome": outcome.value, "summary": summary, "details": diff}
