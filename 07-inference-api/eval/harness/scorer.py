"""Deterministic exact-copy scoring, failure classification, and reporting."""

from __future__ import annotations

import math
from collections import Counter
from typing import Any

from .models import (
    FailureClass,
    OracleResult,
    Outcome,
    Scorecard,
    Task,
    TrialRecord,
)


def compare_exact_bytes(actual: str | None, expected: str) -> bool:
    if actual is None:
        return False
    return actual.encode("utf-8") == expected.encode("utf-8")


def _leading_spaces(line: str) -> int:
    return len(line) - len(line.lstrip(" "))


def _visible_ws(line: str) -> str:
    return line.replace("\r", "\\r").replace("\t", "\\t")


def first_diff_line(actual: str | None, expected: str) -> dict[str, Any] | None:
    if actual is None:
        return {"reason": "missing_output", "line": 0, "expected": None, "actual": None}
    if actual.encode("utf-8") == expected.encode("utf-8"):
        return None
    exp_lines = expected.splitlines(keepends=True)
    act_lines = actual.splitlines(keepends=True)
    limit = max(len(exp_lines), len(act_lines))
    for idx in range(limit):
        exp = exp_lines[idx] if idx < len(exp_lines) else "<EOF>"
        act = act_lines[idx] if idx < len(act_lines) else "<EOF>"
        if exp != act:
            return {
                "line": idx + 1,
                "expected": _visible_ws(exp.rstrip("\n")),
                "actual": _visible_ws(act.rstrip("\n")),
                "expected_eol": "CRLF" if exp.endswith("\r\n") else ("LF" if exp.endswith("\n") else "NONE"),
                "actual_eol": "CRLF" if act.endswith("\r\n") else ("LF" if act.endswith("\n") else "NONE"),
                "expected_leading_ws": exp[: len(exp) - len(exp.lstrip(" \t"))] if exp != "<EOF>" else "",
                "actual_leading_ws": act[: len(act) - len(act.lstrip(" \t"))] if act != "<EOF>" else "",
            }
    return {"reason": "byte_mismatch", "line": 1, "expected": "", "actual": ""}


def run_functional_checks(actual: str | None, checks: list[dict[str, Any]]) -> tuple[bool, list[str]]:
    if actual is None:
        return False, ["missing file content"]
    failures: list[str] = []
    for check in checks:
        kind = check.get("type")
        if kind == "contains":
            value = check["value"]
            if value not in actual:
                failures.append(f"missing required text: {value!r}")
        elif kind == "not_contains":
            value = check["value"]
            if value in actual:
                failures.append(f"forbidden text still present: {value!r}")
        elif kind == "line_indent":
            substr = check["substring"]
            expected_spaces = int(check["spaces"])
            matches = [line for line in actual.splitlines() if substr in line]
            if not matches:
                failures.append(f"line containing {substr!r} not found")
            elif _leading_spaces(matches[0]) != expected_spaces:
                failures.append(
                    f"line {substr!r} has {_leading_spaces(matches[0])} leading spaces, expected {expected_spaces}"
                )
        else:
            failures.append(f"unknown functional check type: {kind!r}")
    return len(failures) == 0, failures


def classify_failure(
    *,
    exact_pass: bool,
    functional_pass: bool,
    oracle_result: OracleResult | None,
    actual: str | None,
    expected: str,
    error_message: str | None = None,
    no_tool_call: bool = False,
    http_error: bool = False,
    timed_out: bool = False,
) -> FailureClass:
    if exact_pass and functional_pass:
        return FailureClass.NONE
    if timed_out:
        return FailureClass.TIMEOUT
    if http_error:
        return FailureClass.HTTP_ERROR
    if no_tool_call:
        return FailureClass.NO_TOOL_CALL
    msg_parts = [error_message or ""]
    if oracle_result and oracle_result.error_message:
        msg_parts.append(oracle_result.error_message)
    msg = " | ".join(part for part in msg_parts if part).lower()
    if oracle_result and oracle_result.executed_action == "blocked_incomplete_json":
        return FailureClass.INCOMPLETE_TOOL_JSON
    if "cannot create a file from path alone" in msg or "edits" in msg and "array" in msg:
        return FailureClass.SCHEMA_TYPE_ERROR
    if "enoent" in msg or "not found" in msg or "wrong path" in msg:
        return FailureClass.WRONG_PATH
    if "could not find the exact text" in msg:
        return FailureClass.WHITESPACE_INDENT_MISMATCH
    if oracle_result and oracle_result.is_error:
        return FailureClass.TOOL_EXECUTION_ERROR
    if actual is not None and not exact_pass:
        norm_act = actual.replace("\r\n", "\n")
        norm_exp = expected.replace("\r\n", "\n")
        if norm_act == norm_exp:
            return FailureClass.LINE_ENDING_MISMATCH
        same_trailing_nl = norm_act.endswith("\n") == norm_exp.endswith("\n")
        stripped_act = "\n".join(line.lstrip(" \t") for line in norm_act.splitlines())
        stripped_exp = "\n".join(line.lstrip(" \t") for line in norm_exp.splitlines())
        if same_trailing_nl and stripped_act == stripped_exp:
            return FailureClass.WHITESPACE_INDENT_MISMATCH
        return FailureClass.EXACT_COPY_MISMATCH
    if not functional_pass:
        return FailureClass.FUNCTIONAL_CHECK_FAILED
    return FailureClass.EXACT_COPY_MISMATCH


def score_trial(
    *,
    run_id: str,
    task: Task,
    regime: str,
    seed: int,
    is_mock: bool,
    request_ids: list[str],
    attempts: int,
    first_attempt_exact: bool,
    oracle_result: OracleResult | None,
    latency_ms: float,
    prompt_tokens: int = 0,
    cached_tokens: int = 0,
    completion_tokens: int = 0,
    corrections: int = 0,
    error_message: str | None = None,
    no_tool_call: bool = False,
    http_error: bool = False,
    timed_out: bool = False,
    tool_calls: list[dict[str, Any]] | None = None,
) -> TrialRecord:
    actual = oracle_result.final_content if oracle_result else None
    exact_pass = compare_exact_bytes(actual, task.expected_content) and not (
        oracle_result.is_error if oracle_result else True
    )
    func_ok, func_failures = run_functional_checks(actual, task.functional_checks)
    recovered_exact = exact_pass and not first_attempt_exact and attempts > 1
    failure_class = classify_failure(
        exact_pass=exact_pass,
        functional_pass=func_ok,
        oracle_result=oracle_result,
        actual=actual,
        expected=task.expected_content,
        error_message=error_message or ("; ".join(func_failures) if func_failures else None),
        no_tool_call=no_tool_call,
        http_error=http_error,
        timed_out=timed_out,
    )
    diff = None if exact_pass else first_diff_line(actual, task.expected_content)
    return TrialRecord(
        run_id=run_id,
        trial_id=f"{task.id}:{regime}:seed{seed}",
        task_id=task.id,
        cohort=task.cohort,
        regime=regime,
        seed=seed,
        is_mock=is_mock,
        request_ids=request_ids,
        attempts=attempts,
        first_attempt_exact=first_attempt_exact,
        recovered_exact=recovered_exact,
        exact_pass=exact_pass,
        functional_pass=func_ok,
        failure_class=failure_class,
        first_diff=diff,
        error_message=error_message or (oracle_result.error_message if oracle_result else None),
        latency_ms=round(latency_ms, 2),
        prompt_tokens=prompt_tokens,
        cached_tokens=cached_tokens,
        completion_tokens=completion_tokens,
        corrections=corrections,
        tool_calls=list(tool_calls or []),
    )


def _ratio(numerator: int, denominator: int) -> float | None:
    if denominator <= 0:
        return None
    return round(numerator / denominator, 4)


def _percentile(values: list[float], pct: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, math.ceil(pct * len(ordered)) - 1))
    return round(ordered[idx], 2)


def _group_stats(trials: list[TrialRecord]) -> dict[str, Any]:
    total = len(trials)
    exact = sum(1 for t in trials if t.exact_pass)
    first = sum(1 for t in trials if t.first_attempt_exact)
    recovered = sum(1 for t in trials if t.recovered_exact)
    func = sum(1 for t in trials if t.functional_pass)
    return {
        "trials": total,
        "exact_pass": exact,
        "exact_pass_rate": _ratio(exact, total),
        "first_attempt_exact": first,
        "first_attempt_exact_rate": _ratio(first, total),
        "recovered_exact": recovered,
        "functional_pass": func,
        "functional_pass_rate": _ratio(func, total),
    }


def aggregate_scorecard(
    *,
    run_id: str,
    mode: str,
    model_id: str,
    trials: list[TrialRecord],
    expected_trials: int,
    is_mock: bool,
) -> Scorecard:
    completed = len(trials)
    exact = sum(1 for t in trials if t.exact_pass)
    first = sum(1 for t in trials if t.first_attempt_exact)
    recovered = sum(1 for t in trials if t.recovered_exact)
    func = sum(1 for t in trials if t.functional_pass)
    failed_first = completed - first
    failure_counts = dict(
        sorted(Counter(t.failure_class.value for t in trials if t.failure_class != FailureClass.NONE).items())
    )
    cohorts: dict[str, dict[str, Any]] = {}
    for cohort in sorted({t.cohort for t in trials}):
        cohorts[cohort] = _group_stats([t for t in trials if t.cohort == cohort])
    regimes: dict[str, dict[str, Any]] = {}
    for regime in sorted({t.regime for t in trials}):
        regimes[regime] = _group_stats([t for t in trials if t.regime == regime])
    prompt_total = sum(t.prompt_tokens for t in trials)
    cached_total = sum(t.cached_tokens for t in trials)
    completion_total = sum(t.completion_tokens for t in trials)
    corrections_total = sum(t.corrections for t in trials)
    latencies = [t.latency_ms for t in trials]
    replay_ids = [rid for t in trials for rid in t.request_ids]

    if completed == 0:
        outcome = Outcome.BLOCKED
    elif completed < expected_trials:
        outcome = Outcome.PARTIAL
    elif exact == completed:
        outcome = Outcome.PASSED
    else:
        outcome = Outcome.FAILED

    return Scorecard(
        run_id=run_id,
        mode=mode,
        model_id=model_id,
        is_mock=is_mock,
        outcome=outcome,
        expected_trials=expected_trials,
        completed_trials=completed,
        exact_pass_count=exact,
        first_attempt_exact_count=first,
        recovered_exact_count=recovered,
        functional_pass_count=func,
        exact_pass_rate=_ratio(exact, completed),
        first_attempt_exact_rate=_ratio(first, completed),
        recovery_rate=_ratio(recovered, failed_first),
        functional_pass_rate=_ratio(func, completed),
        failure_counts=failure_counts,
        cohorts=cohorts,
        regimes=regimes,
        latency_p50_ms=_percentile(latencies, 0.50),
        latency_p95_ms=_percentile(latencies, 0.95),
        prompt_tokens_total=prompt_total,
        cached_tokens_total=cached_total,
        completion_tokens_total=completion_total,
        cache_hit_rate=_ratio(cached_total, prompt_total),
        corrections_total=corrections_total,
        replay_ids=replay_ids,
    )


def compare_scorecards(
    baseline_trials: list[TrialRecord],
    candidate_trials: list[TrialRecord],
) -> dict[str, Any]:
    base_map = {t.trial_id: t for t in baseline_trials}
    cand_map = {t.trial_id: t for t in candidate_trials}
    common = sorted(set(base_map) & set(cand_map))
    wins: list[str] = []
    losses: list[str] = []
    ties: list[str] = []
    heldout_regressions: list[str] = []
    for key in common:
        b = base_map[key]
        c = cand_map[key]
        if not b.exact_pass and c.exact_pass:
            wins.append(key)
        elif b.exact_pass and not c.exact_pass:
            losses.append(key)
            if c.cohort == "heldout":
                heldout_regressions.append(key)
        else:
            ties.append(key)
    base_rate = _ratio(sum(1 for k in common if base_map[k].exact_pass), len(common))
    cand_rate = _ratio(sum(1 for k in common if cand_map[k].exact_pass), len(common))
    delta = None if base_rate is None or cand_rate is None else round(cand_rate - base_rate, 4)
    return {
        "paired_trials": len(common),
        "only_in_baseline": sorted(set(base_map) - set(cand_map)),
        "only_in_candidate": sorted(set(cand_map) - set(base_map)),
        "baseline_exact_rate": base_rate,
        "candidate_exact_rate": cand_rate,
        "delta_exact_rate": delta,
        "wins": wins,
        "losses": losses,
        "ties_count": len(ties),
        "heldout_regressions": heldout_regressions,
    }


def quality_gate_failures(diff: dict[str, Any], *, expected_trials: int = 23) -> list[str]:
    """Reasons a candidate fails the greedy edit gate. Empty means it passed.

    A pass keeps every baseline exact pass. A different trial on either side,
    or fewer paired trials than the benchmark, is also a failure.
    """
    failures: list[str] = []
    paired = int(diff.get("paired_trials") or 0)
    if paired != expected_trials:
        failures.append(f"paired {paired} trials, expected {expected_trials}")
    if diff.get("only_in_baseline") or diff.get("only_in_candidate"):
        failures.append("baseline and candidate trial sets differ")
    for trial_id in diff.get("losses") or []:
        failures.append(f"exact-pass regression: {trial_id}")
    return failures


def _fmt_pct(value: float | None) -> str:
    return "n/a" if value is None else f"{value * 100:.1f}%"


def render_markdown(card: Scorecard) -> str:
    label = "MOCK (not counted as model trials)" if card.is_mock else card.model_id
    lines = [
        f"# ASM Eval Scorecard — `{card.run_id}`",
        "",
        f"- **Model:** `{label}`",
        f"- **Mode:** `{card.mode}`",
        f"- **Outcome:** `{card.outcome.value}`",
        f"- **Trials completed:** {card.completed_trials} / {card.expected_trials}",
        f"- **Exact pass:** {card.exact_pass_count} ({_fmt_pct(card.exact_pass_rate)})",
        f"- **First-attempt exact:** {card.first_attempt_exact_count} ({_fmt_pct(card.first_attempt_exact_rate)})",
        f"- **Recovered exact:** {card.recovered_exact_count} ({_fmt_pct(card.recovery_rate)} of first-attempt failures)",
        f"- **Functional pass:** {card.functional_pass_count} ({_fmt_pct(card.functional_pass_rate)})",
        f"- **Latency p50 / p95:** {card.latency_p50_ms} ms / {card.latency_p95_ms} ms",
        f"- **Tokens (prompt / cached / completion):** {card.prompt_tokens_total} / {card.cached_tokens_total} ({_fmt_pct(card.cache_hit_rate)}) / {card.completion_tokens_total}",
        f"- **Corrections:** {card.corrections_total}",
    ]
    if card.cohorts:
        lines.extend(["", "## By Cohort", "", "| Cohort | Trials | Exact | First-attempt | Recovered | Functional |", "|---|---:|---:|---:|---:|---:|"])
        for name, stats in sorted(card.cohorts.items()):
            lines.append(
                f"| `{name}` | {stats['trials']} | {_fmt_pct(stats['exact_pass_rate'])} | "
                f"{_fmt_pct(stats['first_attempt_exact_rate'])} | {stats['recovered_exact']} | {_fmt_pct(stats['functional_pass_rate'])} |"
            )
    if card.failure_counts:
        lines.extend(["", "## Failures", "", "| Class | Count |", "|---|---:|"])
        for kind, count in card.failure_counts.items():
            lines.append(f"| `{kind}` | {count} |")
    return "\n".join(lines) + "\n"
