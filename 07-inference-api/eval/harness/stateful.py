"""Stateful Flash Next evaluation scenarios: cold, warm, post-correction, invalidated-prefix, >100k, and read-to-edit."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .models import Outcome, TargetCheckResult


@dataclass(frozen=True)
class StatefulScenario:
    id: str
    description: str
    min_context_tokens: int
    expects_cache_hit: bool
    expects_correction_preserved: bool = False
    expects_cache_reset: bool = False
    journey_read_then_edit: bool = False


DEFAULT_STATEFUL_SCENARIOS: tuple[StatefulScenario, ...] = (
    StatefulScenario(
        id="cold-prefill",
        description="Initial edit task on an unseen prefix; records baseline prefill cost and exactness.",
        min_context_tokens=0,
        expects_cache_hit=False,
    ),
    StatefulScenario(
        id="warm-prefix-reuse",
        description="Follow-up edit sharing the same prefix; requires cached_tokens > 0 and exact match.",
        min_context_tokens=512,
        expects_cache_hit=True,
    ),
    StatefulScenario(
        id="post-correction-prefix",
        description="Request immediately after a tool correction() pass; verifies checkpoint is preserved (cached_tokens > 0).",
        min_context_tokens=512,
        expects_cache_hit=True,
        expects_correction_preserved=True,
    ),
    StatefulScenario(
        id="invalidated-prefix",
        description="Early-prefix edit forces cache invalidation (cached_tokens == 0) with exact edit output.",
        min_context_tokens=512,
        expects_cache_hit=False,
        expects_cache_reset=True,
    ),
    StatefulScenario(
        id="long-context-100k",
        description="Paired edit task padded past 100k tokens verifying exact indentation under long context.",
        min_context_tokens=100_000,
        expects_cache_hit=False,
    ),
    StatefulScenario(
        id="read-to-edit-journey",
        description="Two-step read (mid-file slice starting with spaces) followed by edit using observed indentation.",
        min_context_tokens=0,
        expects_cache_hit=False,
        journey_read_then_edit=True,
    ),
)


def evaluate_stateful_observations(observations: list[dict[str, Any]]) -> dict[str, Any]:
    """Validate observed cache/correction/exactness invariants against the frozen scenario contract."""
    by_id = {obs["scenario_id"]: obs for obs in observations}
    results = []
    for scenario in DEFAULT_STATEFUL_SCENARIOS:
        obs = by_id.get(scenario.id)
        if obs is None:
            results.append({"id": scenario.id, "passed": False, "reason": "missing observation"})
            continue
        errors = []
        if not obs.get("exact_pass", False):
            errors.append("exact edit mismatch")
        cached = int(obs.get("cached_tokens", 0))
        prompt = int(obs.get("prompt_tokens", 0))
        if prompt < scenario.min_context_tokens:
            errors.append(f"prompt_tokens {prompt} < required {scenario.min_context_tokens}")
        if scenario.expects_cache_hit and cached <= 0:
            errors.append(f"expected prefix cache hit, got cached_tokens={cached}")
        if scenario.expects_cache_reset and cached != 0:
            errors.append(f"expected cache reset, got cached_tokens={cached}")
        results.append(
            {
                "id": scenario.id,
                "passed": len(errors) == 0,
                "prompt_tokens": prompt,
                "cached_tokens": cached,
                "errors": errors,
            }
        )
    passed = all(r["passed"] for r in results)
    return {
        "outcome": Outcome.PASSED.value if passed else Outcome.FAILED.value,
        "passed": passed,
        "scenarios": results,
    }


def blocked_stateful_report(gpu_check: TargetCheckResult) -> dict[str, Any]:
    return {
        "outcome": Outcome.BLOCKED.value,
        "reason": gpu_check.reason,
        "scenarios_planned": [s.id for s in DEFAULT_STATEFUL_SCENARIOS],
        "scenarios_completed": 0,
        "details": gpu_check.details,
    }
