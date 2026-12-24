"""Normalize model tool calls for the oracle and for saved trial records."""

from __future__ import annotations

import json
from typing import Any


def oracle_call(tool_call: dict[str, Any]) -> dict[str, str]:
    """Return the name and raw JSON arguments the oracle expects."""
    function = tool_call.get("function") or {}
    raw_args = function.get("arguments")
    arguments = raw_args if isinstance(raw_args, str) else json.dumps(raw_args)
    return {"name": str(function.get("name", "")), "raw_arguments": arguments}


def recorded_call(tool_call: dict[str, Any]) -> dict[str, Any]:
    """Return the tool name, path, and parsed arguments for a trial record."""
    payload = oracle_call(tool_call)
    parsed: Any = payload["raw_arguments"]
    path = None
    try:
        parsed = json.loads(payload["raw_arguments"])
    except json.JSONDecodeError:
        parsed = payload["raw_arguments"]
    if isinstance(parsed, dict):
        raw_path = parsed.get("path", parsed.get("file_path"))
        if isinstance(raw_path, str):
            path = raw_path
    return {"name": payload["name"], "path": path, "arguments": parsed}
