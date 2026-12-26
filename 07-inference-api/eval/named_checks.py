"""Discover official CPU checks and give each one a stable scorecard id."""

from __future__ import annotations

import sys
import unittest
from dataclasses import dataclass
from pathlib import Path

from harness.config import load_manifest, load_tasks
from scorecard.catalog import home_suite_id, test_description, test_group, test_title


PREFILL_MODULE = "test_prefill_replay"
HANDOFF_PREFIX = "handoff-"
MUTATION_PREFIX = "mutation-"
MOCK_PREFIX = "mock-"

PI_MUTATION_IDS = (
    "plus_one_space",
    "minus_one_space",
    "tab_to_spaces",
    "crlf_to_lf",
    "drop_trailing_newline",
    "stringified_edits_array",
    "wrong_path",
    "truncated_json_raw_args",
)

MOCK_WORKER_CHECKS = (
    "frame_roundtrip_whitespace_unicode",
    "limit_word_bits_28_to_31",
    "detects_first_token_divergence",
    "detects_extra_leading_space_byte",
    "clean_match_reports_none",
)


@dataclass(frozen=True)
class NamedCheck:
    test_id: str
    group: str
    runner: str
    selector: str


def prepare_eval_imports(eval_dir: Path) -> None:
    eval_path = str(eval_dir)
    tests_path = str(eval_dir / "tests")
    if eval_path not in sys.path:
        sys.path.insert(0, eval_path)
    if tests_path not in sys.path:
        sys.path.insert(0, tests_path)


def humanize_test_id(test_id: str) -> str:
    text = test_id.removeprefix("test_").replace("_", " ").replace("-", " ").strip()
    if not text:
        return test_id
    return text[0].upper() + text[1:]


def check_title(test_id: str) -> str:
    titled = test_title(test_id)
    if titled != test_id:
        return titled
    return humanize_test_id(test_id)


def check_description(test_id: str, fallback: str) -> str:
    return test_description(test_id, fallback) or fallback


def python_check_group(case: unittest.TestCase) -> str:
    catalog_group = test_group(case._testMethodName)
    if catalog_group:
        return catalog_group
    if case.__class__.__module__ == PREFILL_MODULE:
        return "prefill-replay"
    return "eval-unit"


def belongs_to_eval_checks(group: str) -> bool:
    return home_suite_id(group) == "eval-checks"


def discover_python_checks(eval_dir: Path) -> list[NamedCheck]:
    prepare_eval_imports(eval_dir)
    loader = unittest.TestLoader()
    suite = unittest.TestSuite()
    suite.addTests(loader.discover(str(eval_dir / "tests"), pattern="test_*.py"))
    suite.addTests(loader.loadTestsFromName(PREFILL_MODULE))
    checks: list[NamedCheck] = []
    seen: set[str] = set()
    for case in iter_cases(suite):
        test_id = case._testMethodName
        if test_id in seen:
            raise ValueError(f"duplicate python check id: {test_id}")
        seen.add(test_id)
        group = python_check_group(case)
        if not belongs_to_eval_checks(group):
            continue
        checks.append(
            NamedCheck(
                test_id=test_id,
                group=group,
                runner="python",
                selector=case.id(),
            )
        )
    return checks


def iter_cases(suite: unittest.TestSuite) -> list[unittest.TestCase]:
    cases: list[unittest.TestCase] = []
    for item in suite:
        if isinstance(item, unittest.TestSuite):
            cases.extend(iter_cases(item))
        else:
            cases.append(item)
    return cases


def discover_harness_checks(eval_dir: Path) -> list[NamedCheck]:
    manifest = load_manifest(eval_dir)
    tasks = load_tasks(manifest, eval_dir, verify_hashes=True)
    checks = [
        NamedCheck(
            test_id=f"{HANDOFF_PREFIX}{task.id}",
            group="handoff",
            runner="harness",
            selector=task.id,
        )
        for task in tasks
    ]
    checks.extend(
        NamedCheck(
            test_id=f"{MUTATION_PREFIX}{mutation_id}",
            group="mutations",
            runner="harness",
            selector=mutation_id,
        )
        for mutation_id in PI_MUTATION_IDS
    )
    checks.extend(
        NamedCheck(
            test_id=f"{MOCK_PREFIX}{name}",
            group="worker-mock",
            runner="harness",
            selector=name,
        )
        for name in MOCK_WORKER_CHECKS
    )
    return checks


def discover_cpu_checks(eval_dir: Path) -> list[NamedCheck]:
    return discover_python_checks(eval_dir) + discover_harness_checks(eval_dir)
