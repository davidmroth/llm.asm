"""Typed domain models for the ASM Flash Next evaluation harness."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any


class RunMode(str, Enum):
    CI = "ci"
    SCORE = "score"
    DIAGNOSE = "diagnose"
    COMPARE = "compare"


class Outcome(str, Enum):
    PASSED = "passed"
    FAILED = "failed"
    BLOCKED = "blocked"
    PARTIAL = "partial"
    UNAVAILABLE = "unavailable"


class FailureClass(str, Enum):
    NONE = "none"
    WHITESPACE_INDENT_MISMATCH = "whitespace_indent_mismatch"
    LINE_ENDING_MISMATCH = "line_ending_mismatch"
    EXACT_COPY_MISMATCH = "exact_copy_mismatch"
    FUNCTIONAL_CHECK_FAILED = "functional_check_failed"
    SCHEMA_TYPE_ERROR = "schema_type_error"
    ASM_PARSE_REJECTED = "asm_parse_rejected"
    INCOMPLETE_TOOL_JSON = "incomplete_tool_json"
    WRONG_PATH = "wrong_path"
    TOOL_EXECUTION_ERROR = "tool_execution_error"
    NO_TOOL_CALL = "no_tool_call"
    HTTP_ERROR = "http_error"
    TIMEOUT = "timeout"


class Attribution(str, Enum):
    EXACT_PASS = "exact_pass"
    DETERMINISTIC_ASM_BUG = "deterministic_asm_bug"
    RUNTIME_DRIFT = "runtime_drift"
    BASE_MODEL_BEHAVIOR = "base_model_behavior"
    UNRESOLVED_ATTRIBUTION = "unresolved_attribution"


@dataclass(frozen=True)
class Task:
    id: str
    cohort: str
    path: str
    language: str
    prompt: str
    input_content: str
    expected_content: str
    expected_sha256: str
    reference_edit: dict[str, Any]
    functional_checks: list[dict[str, Any]]
    tags: list[str] = field(default_factory=list)
    read_window: dict[str, int] | None = None
    journey: bool = False
    incident_ref: str | None = None
    observed_failure: str | None = None


@dataclass(frozen=True)
class Mutation:
    id: str
    layer: str
    expected_failure_class: str
    description: str


@dataclass(frozen=True)
class Regime:
    name: str
    temperature: float
    top_k: int
    top_p: float
    seeds: list[int]


@dataclass(frozen=True)
class Budget:
    max_output_tokens: int
    per_trial_timeout_s: int
    max_recovery_attempts: int
    total_wall_clock_s: int
    max_trials_per_run: int


@dataclass(frozen=True)
class TargetCheckResult:
    allowed: bool
    outcome: Outcome
    reason: str
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["outcome"] = self.outcome.value
        return payload


@dataclass(frozen=True)
class OracleResult:
    ok: bool
    executed_action: str
    is_error: bool
    error_message: str | None
    final_content: str | None
    output_text: str | None
    details: dict[str, Any] = field(default_factory=dict)


@dataclass
class TrialRecord:
    run_id: str
    trial_id: str
    task_id: str
    cohort: str
    regime: str
    seed: int
    is_mock: bool
    request_ids: list[str]
    attempts: int
    first_attempt_exact: bool
    recovered_exact: bool
    exact_pass: bool
    functional_pass: bool
    failure_class: FailureClass
    first_diff: dict[str, Any] | None
    error_message: str | None
    latency_ms: float
    prompt_tokens: int
    cached_tokens: int
    completion_tokens: int
    corrections: int = 0
    tool_calls: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["failure_class"] = self.failure_class.value
        return payload

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "TrialRecord":
        copy = dict(raw)
        copy["failure_class"] = FailureClass(copy["failure_class"])
        copy.setdefault("tool_calls", [])
        return cls(**copy)


@dataclass(frozen=True)
class Divergence:
    layer: str
    index: int
    expected_id: int | None
    actual_id: int | None
    expected_bytes_b64: str | None
    actual_bytes_b64: str | None
    context: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class Scorecard:
    run_id: str
    mode: str
    model_id: str
    is_mock: bool
    outcome: Outcome
    expected_trials: int
    completed_trials: int
    exact_pass_count: int
    first_attempt_exact_count: int
    recovered_exact_count: int
    functional_pass_count: int
    exact_pass_rate: float | None
    first_attempt_exact_rate: float | None
    recovery_rate: float | None
    functional_pass_rate: float | None
    failure_counts: dict[str, int]
    cohorts: dict[str, dict[str, Any]]
    regimes: dict[str, dict[str, Any]]
    latency_p50_ms: float | None
    latency_p95_ms: float | None
    prompt_tokens_total: int
    cached_tokens_total: int
    completion_tokens_total: int
    cache_hit_rate: float | None
    corrections_total: int
    replay_ids: list[str]

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["outcome"] = self.outcome.value
        return payload
