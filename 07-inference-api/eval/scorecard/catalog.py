"""Human names and descriptions for scorecard suites and tests."""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Any

CATALOG_PATH = Path(__file__).resolve().parent.parent / "test_catalog.json"


@lru_cache(maxsize=1)
def load_catalog() -> dict[str, Any]:
    return json.loads(CATALOG_PATH.read_text(encoding="utf-8"))


def suite_title(suite_id: str | None) -> str:
    suite = (suite_id or "").strip()
    entry = load_catalog().get("suites", {}).get(suite) or {}
    name = str(entry.get("name") or "").strip()
    return name or suite or "Test suite"


def suite_description(suite_id: str | None) -> str | None:
    suite = (suite_id or "").strip()
    entry = load_catalog().get("suites", {}).get(suite) or {}
    text = str(entry.get("description") or "").strip()
    return text or None


HOME_SUITE_BY_GROUP = {
    "crash-safeguards": "crash-safeguards",
    "tool-calling": "tool-calling",
    "gpu-check": "gpu-check",
    "quick-greedy": "quick-greedy",
    "variants": "greedy-23",
    "incidents": "greedy-23",
    "heldout": "greedy-23",
    "full": "fast-suite",
    "checks": "fast-suite",
}


def group_title(group_id: str | None) -> str:
    group = (group_id or "").strip()
    name = str(load_catalog().get("groups", {}).get(group) or "").strip()
    return name or group or "Tests"


def home_suite_id(group_id: str | None) -> str:
    group = (group_id or "").strip()
    return HOME_SUITE_BY_GROUP.get(group, "eval-checks")


def test_entry(test_id: str | None) -> dict[str, str]:
    key = (test_id or "").strip()
    raw = load_catalog().get("tests", {}).get(key) or {}
    name = str(raw.get("name") or "").strip()
    description = str(raw.get("description") or "").strip()
    group = str(raw.get("group") or "").strip()
    return {"name": name, "description": description, "group": group}


def test_group(test_id: str | None) -> str | None:
    group = test_entry(test_id)["group"]
    return group or None


def test_title(test_id: str | None, fallback: str | None = None) -> str:
    entry = test_entry(test_id)
    if entry["name"]:
        return entry["name"]
    if fallback and fallback.strip() and fallback.strip() != (test_id or "").strip():
        return fallback.strip()
    return (test_id or "").strip() or "Test"


def test_description(test_id: str | None, fallback: str | None = None) -> str | None:
    entry = test_entry(test_id)
    if entry["description"]:
        return entry["description"]
    text = (fallback or "").strip()
    return text or None


def enrich_test_row(row: dict[str, Any]) -> dict[str, Any]:
    enriched = dict(row)
    test_id = str(enriched.get("test_id") or "")
    enriched["name"] = test_title(test_id, enriched.get("name"))
    description = test_description(test_id, enriched.get("description"))
    if description:
        enriched["description"] = description
    catalog_group = test_group(test_id)
    if catalog_group:
        enriched["group"] = catalog_group
    if enriched.get("group"):
        enriched["group_name"] = group_title(str(enriched.get("group")))
    return enriched


def enrich_snapshot(snapshot: dict[str, Any]) -> dict[str, Any]:
    enriched = dict(snapshot)
    suite_id = enriched.get("suite_id")
    enriched["suite_name"] = suite_title(suite_id if isinstance(suite_id, str) else None)
    description = suite_description(suite_id if isinstance(suite_id, str) else None)
    if description:
        enriched["description"] = description
    enriched["tests"] = [enrich_test_row(row) for row in enriched.get("tests") or []]
    return enriched
