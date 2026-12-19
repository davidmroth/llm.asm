"""Manifest, fixture, and expected-hash loading with integrity checks."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from .models import Budget, Mutation, Regime, Task


class EvalConfigError(ValueError):
    """Raised when benchmark manifest or frozen fixtures fail validation."""


def default_eval_dir() -> Path:
    return Path(__file__).resolve().parent.parent


def _read_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise EvalConfigError(f"missing required eval file: {path}")
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise EvalConfigError(f"invalid JSON in {path}: {exc}") from exc
    if not isinstance(data, dict):
        raise EvalConfigError(f"expected JSON object in {path}")
    return data


def load_manifest(eval_dir: Path | None = None) -> dict[str, Any]:
    root = eval_dir or default_eval_dir()
    manifest = _read_json(root / "manifest.json")
    for key in ("benchmark_id", "pinned_runtime", "cohorts", "regimes", "budgets", "safety", "expected_hashes_file", "mutations_file"):
        if key not in manifest:
            raise EvalConfigError(f"manifest missing required key: {key}")
    return manifest


def load_expected_hashes(manifest: dict[str, Any], eval_dir: Path | None = None) -> dict[str, str]:
    root = eval_dir or default_eval_dir()
    raw = _read_json(root / manifest["expected_hashes_file"])
    return {str(k): str(v) for k, v in raw.items()}


def load_tasks(
    manifest: dict[str, Any],
    eval_dir: Path | None = None,
    cohort_filter: list[str] | None = None,
    verify_hashes: bool = True,
) -> list[Task]:
    root = eval_dir or default_eval_dir()
    hashes = load_expected_hashes(manifest, root)
    tasks: list[Task] = []
    seen_ids: set[str] = set()
    allowed = set(cohort_filter) if cohort_filter else None

    for cohort_name, spec in manifest["cohorts"].items():
        if allowed is not None and cohort_name not in allowed:
            continue
        data = _read_json(root / spec["file"])
        raw_tasks = data.get("tasks")
        if not isinstance(raw_tasks, list):
            raise EvalConfigError(f"cohort {cohort_name} missing tasks list")
        if len(raw_tasks) != spec["task_count"]:
            raise EvalConfigError(
                f"cohort {cohort_name} task count mismatch: expected {spec['task_count']}, got {len(raw_tasks)}"
            )
        for item in raw_tasks:
            task_id = item["id"]
            if task_id in seen_ids:
                raise EvalConfigError(f"duplicate task id: {task_id}")
            seen_ids.add(task_id)
            expected = item["expected_content"]
            expected_hash = hashes.get(task_id)
            if not expected_hash:
                raise EvalConfigError(f"missing frozen hash for task {task_id}")
            if verify_hashes:
                actual_hash = hashlib.sha256(expected.encode("utf-8")).hexdigest()
                if actual_hash != expected_hash:
                    raise EvalConfigError(
                        f"frozen expected hash mismatch for {task_id}: expected {expected_hash}, got {actual_hash}"
                    )
            tasks.append(
                Task(
                    id=task_id,
                    cohort=cohort_name,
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
                    incident_ref=item.get("incident_ref"),
                    observed_failure=item.get("observed_failure"),
                )
            )
    if allowed is not None and not tasks:
        raise EvalConfigError(f"no tasks matched cohort filter: {sorted(allowed)}")
    return tasks


def load_mutations(manifest: dict[str, Any], eval_dir: Path | None = None) -> list[Mutation]:
    root = eval_dir or default_eval_dir()
    data = _read_json(root / manifest["mutations_file"])
    raw = data.get("mutations")
    if not isinstance(raw, list) or not raw:
        raise EvalConfigError("mutations file must contain a non-empty list")
    return [
        Mutation(
            id=item["id"],
            layer=item["layer"],
            expected_failure_class=item["expected_failure_class"],
            description=item["description"],
        )
        for item in raw
    ]


def load_regimes(manifest: dict[str, Any], regime_filter: list[str] | None = None) -> list[Regime]:
    allowed = set(regime_filter) if regime_filter else None
    regimes: list[Regime] = []
    for name, cfg in manifest["regimes"].items():
        if allowed is not None and name not in allowed:
            continue
        regimes.append(
            Regime(
                name=name,
                temperature=float(cfg["temperature"]),
                top_k=int(cfg["top_k"]),
                top_p=float(cfg["top_p"]),
                seeds=[int(s) for s in cfg["seeds"]],
            )
        )
    if not regimes:
        raise EvalConfigError(f"no regimes matched filter: {sorted(allowed or [])}")
    return regimes


def load_budget(manifest: dict[str, Any]) -> Budget:
    cfg = manifest["budgets"]
    return Budget(
        max_output_tokens=int(cfg["max_output_tokens"]),
        per_trial_timeout_s=int(cfg["per_trial_timeout_s"]),
        max_recovery_attempts=int(cfg["max_recovery_attempts"]),
        total_wall_clock_s=int(cfg["total_wall_clock_s"]),
        max_trials_per_run=int(cfg["max_trials_per_run"]),
    )
