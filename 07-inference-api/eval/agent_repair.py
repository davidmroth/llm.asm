"""Run one production-shaped repair turn against a chat-completions endpoint."""

from __future__ import annotations

import json
import os
import shutil
import tempfile
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from agent_loop import (
    PRODUCTION_MAX_TOKENS,
    AgentTurnEvidence,
    ToolUse,
    score_agent_turn,
)
from harness.runner import TOOL_SCHEMAS


EVAL_DIR = Path(__file__).resolve().parent
FIXTURE_DIR = EVAL_DIR / "fixtures" / "agent-loop"
TARGET_FILE = "src/game/victory/RoutWin.ts"
MAX_TOOL_ROUNDS = 12
READ_LIMIT = 200


def fixture_text(relative: str) -> str:
    return (FIXTURE_DIR / relative).read_text(encoding="utf-8")


def declared_function_name(line: str) -> str | None:
    tokens = line.split()
    if len(tokens) < 3:
        return None
    if tokens[0] != "export" or tokens[1] != "function":
        return None
    signature = tokens[2]
    parts = signature.split("(", 1)
    return parts[0]


def duplicate_export_count(source: str) -> int:
    count = 0
    for line in source.splitlines():
        if declared_function_name(line) == "hasRoutedOffField":
            count += 1
    return count


def repair_is_complete(workspace: Path) -> bool:
    source = (workspace / TARGET_FILE).read_text(encoding="utf-8")
    return duplicate_export_count(source) == 1 and "routLineZ" in source


def copy_fixture(workspace: Path) -> None:
    shutil.copytree(FIXTURE_DIR, workspace, dirs_exist_ok=True)


def resolve_workspace_path(workspace: Path, raw_path: str) -> Path:
    candidate = (workspace / raw_path).resolve()
    workspace_root = workspace.resolve()
    if candidate != workspace_root and workspace_root not in candidate.parents:
        raise ValueError(f"path escapes workspace: {raw_path}")
    return candidate


def read_tool(workspace: Path, arguments: dict[str, Any]) -> str:
    path = resolve_workspace_path(workspace, str(arguments["path"]))
    text = path.read_text(encoding="utf-8")
    offset = int(arguments.get("offset") or 1)
    limit = int(arguments.get("limit") or READ_LIMIT)
    lines = text.splitlines(keepends=True)
    start = max(0, offset - 1)
    return "".join(lines[start : start + limit])


def edit_tool(workspace: Path, arguments: dict[str, Any]) -> str:
    path = resolve_workspace_path(workspace, str(arguments["path"]))
    text = path.read_text(encoding="utf-8")
    for edit in arguments.get("edits") or []:
        old = str(edit["oldText"])
        new = str(edit["newText"])
        if old not in text:
            raise ValueError(f"oldText not found in {arguments['path']}")
        text = text.replace(old, new, 1)
    path.write_text(text, encoding="utf-8")
    return f"updated {arguments['path']}"


def write_tool(workspace: Path, arguments: dict[str, Any]) -> str:
    path = resolve_workspace_path(workspace, str(arguments["path"]))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(str(arguments["content"]), encoding="utf-8")
    return f"wrote {arguments['path']}"


def run_tool(workspace: Path, name: str, arguments: dict[str, Any]) -> str:
    if name == "read":
        return read_tool(workspace, arguments)
    if name == "edit":
        return edit_tool(workspace, arguments)
    if name == "write":
        return write_tool(workspace, arguments)
    raise ValueError(f"unsupported tool: {name}")


def post_chat(endpoint: str, payload: dict[str, Any], timeout_s: int) -> dict[str, Any]:
    headers = {"Content-Type": "application/json"}
    api_key = os.environ.get("ASM_API_KEY") or os.environ.get("API_KEY")
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    request = Request(
        endpoint.rstrip("/") + "/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    try:
        with urlopen(request, timeout=timeout_s) as response:
            return json.loads(response.read().decode("utf-8"))
    except HTTPError as exc:
        body = exc.read().decode("utf-8", "replace")
        raise RuntimeError(f"HTTP {exc.code}: {body}") from exc
    except URLError as exc:
        raise RuntimeError(str(exc.reason)) from exc


def assistant_message(body: dict[str, Any]) -> dict[str, Any]:
    choices = body.get("choices") or []
    if not choices:
        raise RuntimeError("chat response had no choices")
    message = choices[0].get("message") or {}
    if not isinstance(message, dict):
        raise RuntimeError("chat response message was not an object")
    return message


def usage_tokens(body: dict[str, Any]) -> int | None:
    usage = body.get("usage") or {}
    value = usage.get("completion_tokens")
    return int(value) if value is not None else None


def finish_reason(body: dict[str, Any]) -> str | None:
    choices = body.get("choices") or []
    if not choices:
        return None
    reason = choices[0].get("finish_reason")
    return str(reason) if reason is not None else None


def task_prompt() -> str:
    return (
        "The build fails because `hasRoutedOffField` is declared twice in "
        f"`{TARGET_FILE}`. Keep one declaration, keep `routLineZ`, and leave "
        "the rest of the file intact. Use the tools. Do not stop at a plan."
    )


def run_repair_turn(
    endpoint: str,
    *,
    model: str = "qwen3.8-flash-next",
    timeout_s: int = 600,
    max_tokens: int = PRODUCTION_MAX_TOKENS,
) -> dict[str, Any]:
    workspace = Path(tempfile.mkdtemp(prefix="asm-agent-loop-"))
    try:
        copy_fixture(workspace)
        evidence = AgentTurnEvidence(max_tokens=max_tokens)
        messages: list[dict[str, Any]] = [
            {
                "role": "system",
                "content": (
                    "You are a coding agent. Use the tools to inspect and repair "
                    "the workspace. Finish the requested repair in this turn."
                ),
            },
            {"role": "user", "content": task_prompt()},
        ]
        generated = 0
        last_reason = None
        for _round in range(MAX_TOOL_ROUNDS):
            body = post_chat(
                endpoint,
                {
                    "model": model,
                    "messages": messages,
                    "tools": TOOL_SCHEMAS,
                    "max_tokens": max_tokens,
                    "temperature": 0,
                    "top_k": 1,
                    "stream": False,
                    "enable_thinking": True,
                    "reasoning_effort": "medium",
                },
                timeout_s,
            )
            message = assistant_message(body)
            last_reason = finish_reason(body)
            tokens = usage_tokens(body)
            if tokens is not None:
                generated += tokens
            reasoning = message.get("reasoning_content")
            if isinstance(reasoning, str) and reasoning:
                evidence.thoughts.append(reasoning)
            content = message.get("content")
            if isinstance(content, str) and content:
                evidence.answers.append(content)
            tool_calls = message.get("tool_calls") or []
            messages.append(
                {
                    "role": "assistant",
                    "content": content,
                    "reasoning_content": reasoning,
                    "tool_calls": tool_calls,
                }
            )
            if not tool_calls:
                break
            for call in tool_calls:
                function = call.get("function") or {}
                name = str(function.get("name") or "")
                raw_arguments = function.get("arguments") or "{}"
                arguments = (
                    json.loads(raw_arguments)
                    if isinstance(raw_arguments, str)
                    else raw_arguments
                )
                path = arguments.get("path") if isinstance(arguments, dict) else None
                try:
                    result = run_tool(workspace, name, arguments)
                    ok = True
                except (OSError, ValueError, KeyError, json.JSONDecodeError) as exc:
                    result = str(exc)
                    ok = False
                evidence.tools.append(
                    ToolUse(name=name, path=str(path) if path else None, ok=ok)
                )
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": call.get("id"),
                        "content": result,
                    }
                )
        evidence.generated_tokens = generated
        evidence.finish_reason = last_reason
        evidence.repair_complete = repair_is_complete(workspace)
        failures = score_agent_turn(evidence)
        return {
            "failures": failures,
            "repair_complete": evidence.repair_complete,
            "tools": [tool.__dict__ for tool in evidence.tools],
            "generated_tokens": generated,
            "finish_reason": last_reason,
        }
    finally:
        shutil.rmtree(workspace, ignore_errors=True)
