"""Block exclusive GPU pauses while the live coding chat is active.

A pause is allowed only when the live conversation has been idle, the
queue is empty, and either the chat is idle past the window or
ASM_ALLOW_LIVE_PAUSE=1 records an approved pause.
"""

from __future__ import annotations

import argparse
import json
import os
import time
import urllib.request
from typing import Any

from live_turn import DEFAULT_DASHBOARD, LIVE_CONVERSATION_ID, load_dashboard

APPROVAL_ENV = "ASM_ALLOW_LIVE_PAUSE"
DEFAULT_IDLE_SECONDS = 6 * 60 * 60


class PauseBlocked(RuntimeError):
    """Exclusive GPU work would interrupt the live chat."""


def approval_granted(environ: dict[str, str] | None = None) -> bool:
    values = os.environ if environ is None else environ
    return values.get(APPROVAL_ENV) == "1"


def queue_is_busy(queue: dict[str, Any] | None) -> bool:
    if not queue:
        return False
    return bool(queue.get("active_count") or queue.get("pending") or queue.get("active"))


def last_conversation_request(
    history: list[dict[str, Any]],
    conversation_id: str,
) -> dict[str, Any] | None:
    matches = [row for row in history if row.get("conversation_id") == conversation_id]
    return matches[-1] if matches else None


def live_chat_is_active(
    dashboard: dict[str, Any],
    conversation_id: str = LIVE_CONVERSATION_ID,
    now: float | None = None,
    idle_seconds: int = DEFAULT_IDLE_SECONDS,
) -> bool:
    if queue_is_busy(dashboard.get("queue")):
        return True
    last = last_conversation_request(dashboard.get("history") or [], conversation_id)
    if last is None:
        return False
    stamp = float(last.get("queued_at_s") or 0)
    current = time.time() if now is None else now
    return (current - stamp) < idle_seconds


def require_exclusive_gpu_pause(
    dashboard: dict[str, Any],
    approved: bool = False,
    conversation_id: str = LIVE_CONVERSATION_ID,
    now: float | None = None,
    idle_seconds: int = DEFAULT_IDLE_SECONDS,
) -> None:
    if approved:
        return
    if live_chat_is_active(dashboard, conversation_id, now, idle_seconds):
        last = last_conversation_request(dashboard.get("history") or [], conversation_id)
        request_id = last.get("id") if last else "none"
        raise PauseBlocked(
            "live chat is active; exclusive GPU pause needs "
            f"{APPROVAL_ENV}=1 (last conversation request #{request_id})"
        )


def fetch_dashboard(url: str = DEFAULT_DASHBOARD) -> dict[str, Any]:
    try:
        return load_dashboard(url)
    except (OSError, json.JSONDecodeError, urllib.request.URLError) as error:
        raise PauseBlocked(f"cannot read dashboard before an exclusive GPU pause: {error}") from error


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dashboard", default=DEFAULT_DASHBOARD)
    parser.add_argument("--conversation", default=LIVE_CONVERSATION_ID)
    parser.add_argument("--idle-seconds", type=int, default=DEFAULT_IDLE_SECONDS)
    options = parser.parse_args(argv)
    try:
        require_exclusive_gpu_pause(
            fetch_dashboard(options.dashboard),
            approved=approval_granted(),
            conversation_id=options.conversation,
            idle_seconds=options.idle_seconds,
        )
    except PauseBlocked as error:
        print(error, file=__import__("sys").stderr)
        return 1
    print("exclusive GPU pause allowed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
