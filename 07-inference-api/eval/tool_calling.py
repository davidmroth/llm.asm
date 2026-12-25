"""Score model and engine tool calls.

These checks catch wrap-up stalls, rejected tool arguments, extra schema
fields, unmatched shell quotes, and failed read/bash executions. They do
not score harness routing.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any


PRODUCTION_MAX_TOKENS = 16_384
PI_TOOL_SCHEMAS = {
    "read": {
        "required": ("path",),
        "properties": {"path": "string", "offset": "integer", "limit": "integer"},
        "additional_properties": False,
    },
    "bash": {
        "required": ("command",),
        "properties": {"command": "string", "timeout": "integer"},
        "additional_properties": False,
    },
    "shell": {
        "required": ("command",),
        "properties": {"command": "string", "timeout": "integer"},
        "additional_properties": False,
    },
}


@dataclass(frozen=True)
class ToolSchema:
    name: str
    required: tuple[str, ...]
    properties: dict[str, str]
    additional_properties: bool


def schema_for(name: str, schemas: dict[str, dict[str, Any]] | None = None) -> ToolSchema | None:
    catalog = schemas or PI_TOOL_SCHEMAS
    raw = catalog.get(name)
    if raw is None:
        return None
    return ToolSchema(
        name=name,
        required=tuple(raw.get("required") or ()),
        properties=dict(raw.get("properties") or {}),
        additional_properties=bool(raw.get("additional_properties", True)),
    )


def has_unmatched_shell_quote(command: str) -> bool:
    in_single = False
    in_double = False
    escaped = False
    for char in command:
        if escaped:
            escaped = False
            continue
        if char == "\\" and not in_single:
            escaped = True
            continue
        if char == "'" and not in_double:
            in_single = not in_single
            continue
        if char == '"' and not in_single:
            in_double = not in_double
    return in_single or in_double or escaped


def argument_type_matches(value: Any, expected: str) -> bool:
    if expected == "string":
        return isinstance(value, str)
    if expected == "integer":
        return isinstance(value, int) and not isinstance(value, bool)
    if expected == "number":
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    if expected == "boolean":
        return isinstance(value, bool)
    if expected == "object":
        return isinstance(value, dict)
    if expected == "array":
        return isinstance(value, list)
    return True


def score_arguments(name: str, arguments: Any, schemas: dict[str, dict[str, Any]] | None = None) -> list[str]:
    failures: list[str] = []
    if not isinstance(arguments, dict):
        return ["invalid_tool_arguments"]
    schema = schema_for(name, schemas)
    if schema is None:
        return ["undeclared_tool"]
    for key in schema.required:
        if key not in arguments:
            failures.append("missing_required_argument")
            break
    for key, value in arguments.items():
        expected = schema.properties.get(key)
        if expected is None:
            if not schema.additional_properties:
                failures.append("unexpected_tool_argument")
            continue
        if not argument_type_matches(value, expected):
            failures.append("incorrect_tool_argument_type")
    command = arguments.get("command")
    if name in {"bash", "shell"} and isinstance(command, str) and has_unmatched_shell_quote(command):
        failures.append("unmatched_shell_quote")
    return failures


def parse_tool_arguments(raw: Any) -> Any:
    if isinstance(raw, dict):
        return raw
    if isinstance(raw, str):
        try:
            return json.loads(raw)
        except json.JSONDecodeError:
            return None
    return None


def score_tool_call(call: dict[str, Any], schemas: dict[str, dict[str, Any]] | None = None) -> list[str]:
    function = call.get("function") if isinstance(call.get("function"), dict) else call
    name = str(function.get("name") or call.get("name") or "")
    arguments = parse_tool_arguments(function.get("arguments", call.get("arguments")))
    if arguments is None:
        return ["invalid_tool_arguments"]
    return score_arguments(name, arguments, schemas)


def unique(failures: list[str]) -> list[str]:
    seen: list[str] = []
    for item in failures:
        if item not in seen:
            seen.append(item)
    return seen


def score_completion(
    body: dict[str, Any],
    *,
    status: int = 200,
    tools_offered: bool = True,
    thinking_exhausted: bool = False,
    schemas: dict[str, dict[str, Any]] | None = None,
) -> list[str]:
    failures: list[str] = []
    if status == 502:
        message = str(((body.get("error") or {}).get("message")) or "")
        if message == "unexpected tool argument":
            failures.append("unexpected_tool_argument")
        else:
            failures.append("tool_call_rejected")
        return failures
    if status != 200:
        return ["tool_call_rejected"]
    choice = ((body.get("choices") or [{}])[0]) if isinstance(body.get("choices"), list) else {}
    message = choice.get("message") if isinstance(choice.get("message"), dict) else {}
    calls = message.get("tool_calls") if isinstance(message.get("tool_calls"), list) else []
    finish_reason = choice.get("finish_reason")
    if tools_offered and not calls:
        if finish_reason == "length":
            failures.append("length_without_tool_call")
        if thinking_exhausted:
            failures.append("thinking_exhausted_without_tool")
        if finish_reason != "length" and not thinking_exhausted:
            failures.append("missing_tool_call")
    for call in calls:
        if isinstance(call, dict):
            failures.extend(score_tool_call(call, schemas))
    return unique(failures)


def score_dashboard_request(row: dict[str, Any]) -> list[str]:
    failures: list[str] = []
    calls = int(row.get("calls") or 0)
    generated = row.get("generated")
    exhausted = bool((row.get("reasoning") or {}).get("exhausted"))
    status = str(row.get("status") or "")
    if status == "error" and calls == 0:
        failures.append("tool_call_rejected")
    if calls == 0 and generated is not None and int(generated) >= PRODUCTION_MAX_TOKENS:
        failures.append("length_without_tool_call")
    if calls == 0 and exhausted:
        failures.append("thinking_exhausted_without_tool")
    return unique(failures)


def _tool_name(message: dict[str, Any]) -> str:
    raw_call = message.get("rawCall") if isinstance(message.get("rawCall"), dict) else {}
    return str(raw_call.get("name") or message.get("action") or "tool").lower()


def _tool_arguments(message: dict[str, Any]) -> Any:
    raw_call = message.get("rawCall") if isinstance(message.get("rawCall"), dict) else {}
    if "arguments" in raw_call:
        return parse_tool_arguments(raw_call.get("arguments"))
    return None


def _tool_failed(message: dict[str, Any]) -> bool:
    raw_result = message.get("rawResult")
    if isinstance(raw_result, dict) and raw_result.get("isError") is True:
        return True
    status = str(message.get("status") or "").lower()
    return status in {"error", "failed"}


def score_transcript_turn(messages: list[dict[str, Any]]) -> list[str]:
    failures: list[str] = []
    saw_tool = False
    saw_answer = False
    for message in messages:
        kind = message.get("type")
        if kind == "tool":
            saw_tool = True
            name = _tool_name(message)
            arguments = _tool_arguments(message)
            if arguments is not None:
                failures.extend(score_arguments(name, arguments))
            if _tool_failed(message):
                failures.append("tool_execution_failed")
        elif kind in {"assistant", "message"}:
            text = str(message.get("text") or message.get("content") or "")
            if text.strip():
                saw_answer = True
        error = str(message.get("error") or message.get("text") or "")
        if "unexpected tool argument" in error:
            failures.append("unexpected_tool_argument")
    if saw_answer and not saw_tool:
        failures.append("missing_tool_call")
    return unique(failures)


def score_transcript(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    turns: list[dict[str, Any]] = []
    current: list[dict[str, Any]] = []
    turn_index = 0
    for message in messages:
        if message.get("type") == "human":
            if current:
                turn_index += 1
                turns.append({"turn": turn_index, "failures": score_transcript_turn(current)})
            current = []
            continue
        current.append(message)
    if current:
        turn_index += 1
        turns.append({"turn": turn_index, "failures": score_transcript_turn(current)})
    return turns


def transcript_failures(scored_turns: list[dict[str, Any]]) -> list[str]:
    failures: list[str] = []
    for turn in scored_turns:
        for item in turn["failures"]:
            failures.append(f"turn {turn['turn']}: {item}")
    return failures


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    completion = sub.add_parser("score-completion", help="Score one chat completion JSON body.")
    completion.add_argument("path", type=Path)
    completion.add_argument("--status", type=int, default=200)
    completion.add_argument("--thinking-exhausted", action="store_true")
    transcript = sub.add_parser("score-transcript", help="Score a MobileCode message list.")
    transcript.add_argument("path", type=Path)
    dashboard = sub.add_parser("score-dashboard", help="Score dashboard history rows.")
    dashboard.add_argument("path", type=Path)
    dashboard.add_argument("--conversation", default=None)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "score-completion":
        failures = score_completion(
            load_json(args.path),
            status=args.status,
            thinking_exhausted=args.thinking_exhausted,
        )
        json.dump({"failures": failures}, sys.stdout, indent=2)
        sys.stdout.write("\n")
        return 1 if failures else 0
    if args.command == "score-transcript":
        payload = load_json(args.path)
        messages = payload["messages"] if isinstance(payload, dict) else payload
        scored = score_transcript(messages)
        failures = transcript_failures(scored)
        json.dump({"turns": scored, "failures": failures}, sys.stdout, indent=2)
        sys.stdout.write("\n")
        return 1 if failures else 0
    payload = load_json(args.path)
    history = payload["history"] if isinstance(payload, dict) else payload
    scored = []
    for row in history:
        if args.conversation and row.get("conversation_id") != args.conversation:
            continue
        scored.append({"id": row.get("id"), "failures": score_dashboard_request(row)})
    failures = [f"request {row['id']}: {item}" for row in scored for item in row["failures"]]
    json.dump({"requests": scored, "failures": failures}, sys.stdout, indent=2)
    sys.stdout.write("\n")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
