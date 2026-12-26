#!/usr/bin/env python3
"""Replay TotalWar requests 3498 through 3506 against the test API.

The earlier turns rebuild the live cache and shared thinking budget.
Request 3506 is the original CUDA 719 crash request.
"""
from __future__ import annotations

import json
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

API = "http://127.0.0.1:18080"
REPRO_DIR = Path("/home/bot/asm-cuda-719-repro")
REQUEST_IDS = list(range(3498, 3507))
EARLY_MAX_TOKENS = 4096
CRASH_MAX_TOKENS = 2000
CRASH_THINKING_TOKENS = 1183
TARGET_PROMPT = 66632
TARGET_CACHED = 64256
EXPECTED_PROMPTS = {
    3498: 54889,
    3499: 55461,
    3500: 55552,
    3501: 57986,
    3502: 59133,
    3503: 60426,
    3504: 61600,
    3505: 64388,
    3506: 66632,
}


def wait_ready(timeout_s: int = 180) -> None:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(API + "/ready", timeout=3) as response:
                if response.status == 200:
                    print("api_ready", flush=True)
                    return
        except Exception:
            time.sleep(1)
    raise RuntimeError("test API did not become ready")


def request_path(request_id: int) -> Path:
    return REPRO_DIR / f"tw-{request_id}-request.json"


def load_payload(request_id: int) -> dict:
    payload = json.loads(request_path(request_id).read_text(encoding="utf-8"))
    payload["stream"] = True
    payload["stream_options"] = {"include_usage": True}
    payload["max_tokens"] = CRASH_MAX_TOKENS if request_id == 3506 else EARLY_MAX_TOKENS
    return payload


def parse_sse_event(raw_event: str) -> dict | None:
    data_lines = []
    for line in raw_event.splitlines():
        if line.startswith("data:"):
            data_lines.append(line[5:].lstrip())
    if not data_lines:
        return None
    data = "\n".join(data_lines)
    if data == "[DONE]":
        return {"done": True}
    return json.loads(data)


def usage_from_chunk(chunk: dict) -> dict:
    usage = chunk.get("usage") or {}
    cached = ((usage.get("prompt_tokens_details") or {}).get("cached_tokens")) or 0
    return {
        "prompt": int(usage.get("prompt_tokens") or 0),
        "cached": int(cached),
        "generated": int(usage.get("completion_tokens") or 0),
        "finish": ((chunk.get("choices") or [{}])[0].get("finish_reason")),
    }


def stream_complete(label: str, payload: dict, timeout_s: int) -> dict:
    request = urllib.request.Request(
        API + "/v1/chat/completions",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    started = time.time()
    reasoning_chars = 0
    content_chars = 0
    tool_calls = 0
    usage = {"prompt": 0, "cached": 0, "generated": 0, "finish": None}
    try:
        with urllib.request.urlopen(request, timeout=timeout_s) as response:
            http_status = response.status
            buffer = ""
            while True:
                piece = response.read(4096)
                if not piece:
                    break
                buffer += piece.decode("utf-8", errors="replace")
                while "\n\n" in buffer:
                    raw_event, buffer = buffer.split("\n\n", 1)
                    chunk = parse_sse_event(raw_event)
                    if chunk is None or chunk.get("done"):
                        continue
                    if chunk.get("error"):
                        raise RuntimeError(f"{label} stream error: {chunk['error']}")
                    delta = ((chunk.get("choices") or [{}])[0].get("delta") or {})
                    reasoning_chars += len(str(delta.get("reasoning_content") or delta.get("reasoning") or ""))
                    content_chars += len(str(delta.get("content") or ""))
                    tool_calls += len(delta.get("tool_calls") or [])
                    parsed_usage = usage_from_chunk(chunk)
                    if parsed_usage["prompt"] or parsed_usage["generated"] or parsed_usage["finish"]:
                        usage = parsed_usage
    except urllib.error.HTTPError as error:
        detail = error.read().decode(errors="replace")
        result = {
            "label": label,
            "http": error.code,
            "detail": detail[:500],
            "elapsed_ms": int((time.time() - started) * 1000),
        }
        print(json.dumps(result, sort_keys=True), flush=True)
        return result

    result = {
        "label": label,
        "http": http_status,
        "prompt": usage["prompt"],
        "cached": usage["cached"],
        "generated": usage["generated"],
        "finish": usage["finish"],
        "reasoning_chars": reasoning_chars,
        "content_chars": content_chars,
        "tool_calls": tool_calls,
        "elapsed_ms": int((time.time() - started) * 1000),
        "expected_prompt": EXPECTED_PROMPTS.get(int(label)),
    }
    print(json.dumps(result, sort_keys=True), flush=True)
    return result


def main() -> int:
    wait_ready()
    results = []
    for request_id in REQUEST_IDS:
        result = stream_complete(str(request_id), load_payload(request_id), timeout_s=900)
        results.append(result)
        if result.get("http") != 200:
            print(json.dumps({"stopped_on": request_id, "result": result}, sort_keys=True), flush=True)
            return 1
    crash = results[-1]
    summary = {
        "results": results,
        "prompt_match": crash.get("prompt") == TARGET_PROMPT,
        "cached_match": int(crash.get("cached") or 0) >= TARGET_CACHED,
        "passed_crash_point": int(crash.get("generated") or 0) >= CRASH_THINKING_TOKENS,
    }
    print(json.dumps({"summary": summary}, sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as error:
        print(f"repro_failed: {error}", file=sys.stderr, flush=True)
        raise
