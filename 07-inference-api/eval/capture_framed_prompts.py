#!/usr/bin/env python3
"""Ask the capture API to prepare TotalWar 3505 and 3506 framed prompts."""
from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from pathlib import Path

API = "http://127.0.0.1:18080"
REPRO_DIR = Path("/home/bot/asm-cuda-719-repro")
REQUESTS = (
    ("3505", REPRO_DIR / "tw-3505-request.json"),
    ("3506", REPRO_DIR / "tw-3506-request.json"),
)


def wait_ready(timeout_s: int = 60) -> None:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(API + "/ready", timeout=3) as response:
                if response.status == 200:
                    print("api_ready", flush=True)
                    return
        except Exception:
            time.sleep(0.5)
    raise RuntimeError("capture API did not become ready")


def post_request(label: str, path: Path) -> None:
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["stream"] = False
    payload.pop("stream_options", None)
    payload["max_tokens"] = 4
    request = urllib.request.Request(
        API + "/v1/chat/completions",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=120) as response:
            body = json.loads(response.read().decode())
        print(json.dumps({"label": label, "http": 200, "id": body.get("id")}, sort_keys=True), flush=True)
    except urllib.error.HTTPError as error:
        detail = error.read().decode(errors="replace")
        # Dummy capture tokens can end thinking without an answer. The framed
        # prompt is already written before decode starts.
        print(json.dumps({"label": label, "http": error.code, "detail": detail[:300]}, sort_keys=True), flush=True)
        if error.code not in (200, 502):
            raise


def main() -> int:
    wait_ready()
    for label, path in REQUESTS:
        post_request(label, path)
    framed_3505 = REPRO_DIR / "tw-framed-0.bin"
    framed_3506 = REPRO_DIR / "tw-framed-1.bin"
    if not framed_3505.is_file() or not framed_3506.is_file():
        raise RuntimeError("capture worker did not write both framed prompts")
    framed_3505.replace(REPRO_DIR / "tw-3505-framed.bin")
    framed_3506.replace(REPRO_DIR / "tw-3506-framed.bin")
    print(
        json.dumps(
            {
                "framed_3505": (REPRO_DIR / "tw-3505-framed.bin").stat().st_size,
                "framed_3506": (REPRO_DIR / "tw-3506-framed.bin").stat().st_size,
            },
            sort_keys=True,
        ),
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
