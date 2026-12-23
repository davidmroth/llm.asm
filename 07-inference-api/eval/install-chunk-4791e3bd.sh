#!/usr/bin/env bash
# Direct-install the tested worker 4791e3bd. Does not pull GitHub.
set -euo pipefail
umask 077

ROOT="${HOME}/.local/llm-api"
WORKER_SRC="/home/bot/asm-prefill-fix.ARqWoYrQ/06a-qwen3.8-flash-next-cuda/build/layered-overlap/flash-next-worker"
EXPECTED="4791e3bd794da3c70784fe762d37c57f0f26443d5ddce54adb36ff3b7a1ac3b8"
RELEASE="releases/chunk-4791e3bd"
OLD_WORKER="./releases/twohalf-7f2de065/flash-next-worker"
NEW_WORKER="./${RELEASE}/flash-next-worker"
OLD_VISION="./releases/twohalf-7f2de065/flash-next-vision"
NEW_VISION="./${RELEASE}/flash-next-vision"
LIVE_API="./releases/groups-59df699/inference-api"
HOST_CTL="/home/bot/asm-prefill-fix.ARqWoYrQ/07-inference-api/eval/host_ctl.py"
LOCK="${ROOT}/service.lock"
LOG_DIR="/home/bot/asm-prefill-rebuild-deploy"
HEALTH_URL="http://127.0.0.1:8080/health"

mkdir -p "$LOG_DIR"
cd "$ROOT"
exec 8>"${ROOT}/deploy.lock"
if ! flock -n 8; then
  echo "Deployment already running" >&2
  exit 1
fi

health_ok() {
  curl -sf -m 3 -o /dev/null "$HEALTH_URL"
}

wait_health() {
  local attempt
  for attempt in $(seq 1 180); do
    if health_ok; then
      return 0
    fi
    sleep 1
  done
  return 1
}

start_live() {
  nohup /usr/bin/flock -n -F "$LOCK" "$ROOT/run" >/dev/null 2>&1 8>&- &
}

restore_previous() {
  echo "restoring previous launcher"
  if [[ -f "$LOG_DIR/run.before" ]]; then
    cp -p "$LOG_DIR/run.before" "$ROOT/run"
  fi
  local holder
  holder="$(python3 "$HOST_CTL" lock-pid "$LOCK" || true)"
  if [[ -n "$holder" ]]; then
    python3 "$HOST_CTL" stop "$holder"
  fi
  PYTHONPATH="$(dirname "$HOST_CTL")" python3 -c \
    'import host_ctl; host_ctl.wait_until_gpus_idle(2048, attempts=90)'
  start_live
  if wait_health; then
    echo "previous launcher is healthy"
    return 0
  fi
  echo "previous launcher did not return" >&2
  return 1
}

actual="$(sha256sum "$WORKER_SRC" | awk '{print $1}')"
if [[ "$actual" != "$EXPECTED" ]]; then
  echo "tested worker hash mismatch: $actual" >&2
  exit 1
fi
if [[ ! -x "$WORKER_SRC" ]]; then
  echo "tested worker is missing" >&2
  exit 1
fi

cp -p "$ROOT/run" "$LOG_DIR/run.before"
python3 - "$ROOT/run" "$OLD_WORKER" "$NEW_WORKER" "$OLD_VISION" "$NEW_VISION" "$LIVE_API" <<'PY'
from pathlib import Path
import sys

run_path, old_worker, new_worker, old_vision, new_vision, live_api = sys.argv[1:]
text = Path(run_path).read_text()
if text.count(old_worker) != 1 or text.count(old_vision) != 1:
    raise SystemExit("live launcher does not name the current two-half worker and vision once")
if live_api not in text:
    raise SystemExit("live launcher does not keep the current groups API")
Path("/home/bot/asm-prefill-rebuild-deploy/run.next").write_text(
    text.replace(old_worker, new_worker).replace(old_vision, new_vision)
)
PY
sh -n "$LOG_DIR/run.next"

install -d -m 700 "$RELEASE"
install -m 700 "$WORKER_SRC" "$RELEASE/flash-next-worker"
install -m 700 "releases/twohalf-7f2de065/flash-next-vision" "$RELEASE/flash-next-vision"
python3 - "$RELEASE/flash-next-worker" <<'PY'
import hashlib
import json
import time
from pathlib import Path
import sys

worker = Path(sys.argv[1])
digest = hashlib.sha256(worker.read_bytes()).hexdigest()
if digest != "4791e3bd794da3c70784fe762d37c57f0f26443d5ddce54adb36ff3b7a1ac3b8":
    raise SystemExit(f"installed worker hash mismatch: {digest}")
manifest = {
    "sha256": digest,
    "source": "local rebuilt tree matching timing CLI 45261087 and worker 4791e3bd",
    "deployed_at_s": int(time.time()),
}
worker.with_name(worker.name + ".release.json").write_text(json.dumps(manifest) + "\n")
print(digest)
PY

cp -p "$ROOT/run" "$ROOT/run.previous"
install -m 700 "$LOG_DIR/run.next" "$ROOT/run"

holder="$(python3 "$HOST_CTL" lock-pid "$LOCK" || true)"
if [[ -n "$holder" ]]; then
  echo "stopping the live server on port 8080"
  python3 "$HOST_CTL" stop "$holder"
fi
PYTHONPATH="$(dirname "$HOST_CTL")" python3 -c \
  'import host_ctl; host_ctl.wait_until_gpus_idle(2048, attempts=90)'
start_live
if ! wait_health; then
  echo "new worker did not become healthy" >&2
  restore_previous
  exit 1
fi

python3 - <<'PY'
from pathlib import Path
import hashlib
import json
import os
from urllib.request import Request, urlopen

expected = "4791e3bd794da3c70784fe762d37c57f0f26443d5ddce54adb36ff3b7a1ac3b8"
workers = []
for entry in Path("/proc").iterdir():
    if not entry.name.isdigit():
        continue
    try:
        argv = Path(f"/proc/{entry.name}/cmdline").read_bytes().split(b"\0")
        exe = os.readlink(f"/proc/{entry.name}/exe")
    except OSError:
        continue
    if argv and Path(argv[0].decode()).name == "flash-next-worker":
        workers.append((int(entry.name), exe))
if len(workers) != 1:
    raise SystemExit(f"expected one live worker, found {workers}")
pid, exe = workers[0]
digest = hashlib.sha256(Path(exe).read_bytes()).hexdigest()
if digest != expected:
    raise SystemExit(f"live worker hash {digest} from {exe}")
print(f"live worker {pid} {digest}")

key = Path("/home/bot/.local/llm-api/api.key").read_text().strip()
headers = {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}
for path in ("/health", "/v1/models", "/ready"):
    req = Request(f"http://127.0.0.1:8080{path}", headers=headers)
    with urlopen(req, timeout=10) as response:
        if response.status != 200:
            raise SystemExit(f"{path} returned {response.status}")
        print(f"{path} {response.status}")

body = json.dumps({
    "model": "qwen3.8-flash-next",
    "messages": [{"role": "user", "content": "Reply with the single word pong."}],
    "max_tokens": 128,
    "temperature": 0,
}).encode()
req = Request("http://127.0.0.1:8080/v1/chat/completions", data=body, headers=headers)
with urlopen(req, timeout=180) as response:
    payload = json.loads(response.read().decode())
content = payload["choices"][0]["message"]["content"]
print("reply", content)
if "pong" not in content.lower():
    raise SystemExit("short reply did not contain pong")
PY

closed_code="$(curl -s -o /dev/null -w "%{http_code}" --max-time 2 http://127.0.0.1:18080/health || true)"
if [[ "$closed_code" == "000" ]]; then
  echo "port 18080 closed"
else
  echo "port 18080 is still open: $closed_code" >&2
  restore_previous
  exit 1
fi

echo "deploy finished"
