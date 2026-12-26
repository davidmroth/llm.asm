#!/usr/bin/env python3
"""Compare rebuilt TotalWar requests with the known-good 3505/3506 payloads."""
from __future__ import annotations

import json
from pathlib import Path


def load(path: str) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def tool_names(payload: dict) -> list[str]:
    return [tool["function"]["name"] for tool in payload.get("tools") or []]


def compare(label: str, known_path: str, chain_path: str) -> None:
    known = load(known_path)
    chain = load(chain_path)
    print(f"=== {label} ===")
    print("bytes", Path(known_path).stat().st_size, Path(chain_path).stat().st_size)
    print("messages", len(known["messages"]), len(chain["messages"]))
    print("tools", len(known["tools"]), len(chain["tools"]))
    print("tools_equal", tool_names(known) == tool_names(chain))
    print("conversation", known.get("conversation_id"), chain.get("conversation_id"))
    known_sys = str(known["messages"][0].get("content") or "")
    chain_sys = str(chain["messages"][0].get("content") or "")
    print("system_chars", len(known_sys), len(chain_sys), "equal", known_sys == chain_sys)
    if known_sys != chain_sys:
        for index, (left, right) in enumerate(zip(known_sys, chain_sys)):
            if left != right:
                print("system_first_diff", index)
                print("known", repr(known_sys[max(0, index - 80) : index + 80]))
                print("chain", repr(chain_sys[max(0, index - 80) : index + 80]))
                break
        else:
            print("system_prefix_equal_len_diff", len(known_sys), len(chain_sys))
    mismatches = 0
    for index, (left, right) in enumerate(zip(known["messages"], chain["messages"])):
        if left != right:
            mismatches += 1
            if mismatches <= 3:
                print("message_mismatch", index, "known_keys", sorted(left), "chain_keys", sorted(right))
                for key in sorted(set(left) | set(right)):
                    if left.get(key) != right.get(key):
                        lv = left.get(key)
                        rv = right.get(key)
                        print(" ", key, "known_len", len(str(lv)), "chain_len", len(str(rv)))
    print("message_mismatches", mismatches)
    print("known_reason", sum(1 for message in known["messages"] if message.get("reasoning_content")))
    print("chain_reason", sum(1 for message in chain["messages"] if message.get("reasoning_content")))


def main() -> None:
    compare(
        "3505",
        "/tmp/tw-3505-rebuild/request.json",
        "/tmp/tw-chain-rebuild/tw-3505-request.json",
    )
    compare(
        "3506",
        "/tmp/tw-3506-known.json",
        "/tmp/tw-chain-rebuild/tw-3506-request.json",
    )


if __name__ == "__main__":
    main()
