#!/usr/bin/env python3
"""Compare chain-rebuilt TotalWar requests with the known-good 3506 rebuild."""
from __future__ import annotations

import json
import os

CHAIN = "/tmp/tw-chain-rebuild"
KNOWN_3506 = "/tmp/tw-3506-rebuild/request.json"


def summarize(path: str) -> dict:
    data = json.load(open(path, encoding="utf-8"))
    messages = data.get("messages") or []
    assistants = [message for message in messages if message.get("role") == "assistant"]
    tools = data.get("tools") or []
    tool_names = [
        ((tool.get("function") or {}).get("name") or tool.get("name") or "")
        for tool in tools
    ]
    return {
        "path": path,
        "bytes": os.path.getsize(path),
        "messages": len(messages),
        "tools": len(tools),
        "tool_names": tool_names,
        "assistant_reasoning_chars": sum(
            len(str(message.get("reasoning_content") or "")) for message in assistants
        ),
        "system_chars": len(str((messages[0] or {}).get("content") or "")) if messages else 0,
        "last_role": messages[-1].get("role") if messages else None,
        "last_tool_call_id": messages[-1].get("tool_call_id") if messages else None,
        "conversation_id": data.get("conversation_id"),
        "max_tokens": data.get("max_tokens"),
    }


def main() -> None:
    known = summarize(KNOWN_3506)
    print("KNOWN_3506", json.dumps({k: v for k, v in known.items() if k != "tool_names"}))
    print("KNOWN_TOOLS", ",".join(known["tool_names"]))
    for request_id in range(3498, 3507):
        path = f"{CHAIN}/tw-{request_id}-request.json"
        summary = summarize(path)
        print(
            "CHAIN",
            request_id,
            json.dumps({k: v for k, v in summary.items() if k != "tool_names"}),
        )
    chain_3506 = summarize(f"{CHAIN}/tw-3506-request.json")
    missing = sorted(set(known["tool_names"]) - set(chain_3506["tool_names"]))
    extra = sorted(set(chain_3506["tool_names"]) - set(known["tool_names"]))
    print("MISSING_TOOLS", json.dumps(missing))
    print("EXTRA_TOOLS", json.dumps(extra))
    print("SYSTEM_DELTA", known["system_chars"] - chain_3506["system_chars"])
    print("REASON_DELTA", known["assistant_reasoning_chars"] - chain_3506["assistant_reasoning_chars"])


if __name__ == "__main__":
    main()
