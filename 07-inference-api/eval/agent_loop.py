"""Score production-shaped agent turns.

The 23 greedy edits check short exact copies. Live MobileCode turns also
need a finished tool loop: no repeated phrase storm, no output-cap cutoff,
no thinking budget spent with zero tool calls, no stalled re-reads, and
the requested repair actually done.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable


LOOP_GRAM_WORDS = 12
LOOP_GRAM_REPEATS = 8
STALL_READ_COUNT = 3
PRODUCTION_MAX_TOKENS = 16_384
EDIT_TOOL_NAMES = frozenset({"edit", "write", "apply_patch", "strreplace"})
READ_TOOL_NAMES = frozenset({"read", "read_file"})


@dataclass(frozen=True)
class ToolUse:
    name: str
    path: str | None
    ok: bool = True


@dataclass
class AgentTurnEvidence:
    thoughts: list[str] = field(default_factory=list)
    answers: list[str] = field(default_factory=list)
    tools: list[ToolUse] = field(default_factory=list)
    generated_tokens: int | None = None
    max_tokens: int | None = None
    thinking_exhausted: bool = False
    finish_reason: str | None = None
    repair_complete: bool | None = None


def word_grams(text: str, width: int = LOOP_GRAM_WORDS) -> list[str]:
    words = text.split()
    if len(words) < width:
        return []
    last = len(words) - width + 1
    return [" ".join(words[index : index + width]) for index in range(last)]


def top_gram_repeats(text: str, width: int = LOOP_GRAM_WORDS) -> int:
    grams = word_grams(text, width)
    if not grams:
        return 0
    return Counter(grams).most_common(1)[0][1]


def has_repetition_loop(text: str) -> bool:
    return top_gram_repeats(text) >= LOOP_GRAM_REPEATS


def tool_name(raw: str) -> str:
    return raw.strip().lower()


def is_edit_tool(name: str) -> bool:
    return tool_name(name) in EDIT_TOOL_NAMES


def is_read_tool(name: str) -> bool:
    return tool_name(name) in READ_TOOL_NAMES


def stalled_read_paths(tools: Iterable[ToolUse]) -> list[str]:
    reads: Counter[str] = Counter()
    edited: set[str] = set()
    for tool in tools:
        path = tool.path or ""
        if not path:
            continue
        if is_read_tool(tool.name):
            reads[path] += 1
        if is_edit_tool(tool.name):
            edited.add(path)
    stalled = [
        path
        for path, count in reads.items()
        if count >= STALL_READ_COUNT and path not in edited
    ]
    stalled.sort()
    return stalled


def score_agent_turn(evidence: AgentTurnEvidence) -> list[str]:
    failures: list[str] = []
    for thought in evidence.thoughts:
        if has_repetition_loop(thought):
            failures.append("thought_repetition_loop")
            break
    for answer in evidence.answers:
        if has_repetition_loop(answer):
            failures.append("answer_repetition_loop")
            break
    max_tokens = evidence.max_tokens
    generated = evidence.generated_tokens
    if evidence.finish_reason == "length":
        failures.append("output_cut_off")
    if (
        generated is not None
        and max_tokens is not None
        and generated >= max_tokens
    ):
        failures.append("output_cap")
    if evidence.thinking_exhausted and not evidence.tools:
        failures.append("thinking_exhausted_without_tool")
    stalled = stalled_read_paths(evidence.tools)
    if stalled:
        failures.append("stalled_reread")
    if evidence.repair_complete is False:
        failures.append("repair_incomplete")
    return failures


def score_dashboard_request(row: dict[str, Any]) -> list[str]:
    evidence = AgentTurnEvidence(
        generated_tokens=_optional_int(row.get("generated")),
        max_tokens=PRODUCTION_MAX_TOKENS,
        thinking_exhausted=bool((row.get("reasoning") or {}).get("exhausted")),
        tools=[ToolUse(name="tool", path=None)] * int(row.get("calls") or 0),
    )
    return score_agent_turn(evidence)


def _optional_int(value: Any) -> int | None:
    if value is None:
        return None
    return int(value)


def _tool_path(message: dict[str, Any]) -> str | None:
    filename = message.get("filename")
    if isinstance(filename, str) and filename:
        return filename
    raw_call = message.get("rawCall")
    if isinstance(raw_call, dict):
        arguments = raw_call.get("arguments")
        if isinstance(arguments, dict):
            path = arguments.get("path")
            if isinstance(path, str) and path:
                return path
    details = message.get("details")
    if isinstance(details, str) and details:
        return details
    return None


def _tool_ok(message: dict[str, Any]) -> bool:
    raw_result = message.get("rawResult")
    if isinstance(raw_result, dict) and raw_result.get("isError") is True:
        return False
    status = str(message.get("status") or "").lower()
    return status not in {"error", "failed"}


def turns_from_transcript(messages: list[dict[str, Any]]) -> list[AgentTurnEvidence]:
    turns: list[AgentTurnEvidence] = []
    current: AgentTurnEvidence | None = None
    for message in messages:
        kind = message.get("type")
        if kind == "human":
            current = AgentTurnEvidence()
            turns.append(current)
            continue
        if current is None:
            continue
        if kind == "thought":
            current.thoughts.append(str(message.get("detail") or ""))
        elif kind in {"assistant", "message"}:
            current.answers.append(str(message.get("text") or message.get("content") or ""))
        elif kind == "tool":
            raw_call = message.get("rawCall") if isinstance(message.get("rawCall"), dict) else {}
            name = str(raw_call.get("name") or message.get("action") or "tool")
            current.tools.append(
                ToolUse(name=name, path=_tool_path(message), ok=_tool_ok(message))
            )
    return turns


def score_transcript(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    scored = []
    for index, turn in enumerate(turns_from_transcript(messages), start=1):
        failures = score_agent_turn(turn)
        scored.append(
            {
                "turn": index,
                "failures": failures,
                "tools": len(turn.tools),
                "thoughts": len(turn.thoughts),
                "answers": len(turn.answers),
            }
        )
    return scored


def score_dashboard_history(
    history: list[dict[str, Any]], conversation_id: str | None = None
) -> list[dict[str, Any]]:
    scored = []
    for row in history:
        if conversation_id and row.get("conversation_id") != conversation_id:
            continue
        failures = score_dashboard_request(row)
        scored.append({"id": row.get("id"), "failures": failures})
    return scored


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
    transcript = sub.add_parser("score-transcript", help="Score a MobileCode message list.")
    transcript.add_argument("path", type=Path)
    dashboard = sub.add_parser("score-dashboard", help="Score dashboard history rows.")
    dashboard.add_argument("path", type=Path)
    dashboard.add_argument("--conversation", default=None)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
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
    scored = score_dashboard_history(history, args.conversation)
    failures = [
        f"request {row['id']}: {item}"
        for row in scored
        for item in row["failures"]
    ]
    json.dump({"requests": scored, "failures": failures}, sys.stdout, indent=2)
    sys.stdout.write("\n")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
