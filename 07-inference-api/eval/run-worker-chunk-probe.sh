#!/usr/bin/env bash
# Separate a first-request 8,192 resize from a resize after a 4,096 read.
# Restores port 8080. This does not deploy.
set -euo pipefail

MODEL="${ASM_MODEL:-/home/bot/models/flash-next.asmbin}"
PLE="${ASM_PLE:-${MODEL}.ple.bin}"
LOCK="${ASM_SERVICE_LOCK:-/home/bot/.local/llm-api/service.lock}"
HEALTH_URL="${ASM_HEALTH_URL:-http://127.0.0.1:8080/health}"
REPO_ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
EVAL_DIR="$REPO_ROOT/07-inference-api/eval"
HOST_CTL="$EVAL_DIR/host_ctl.py"
WORKER_BIN="$REPO_ROOT/06a-qwen3.8-flash-next-cuda/build/layered-overlap/flash-next-worker"
LOG_DIR="${ASM_WORKER_CHUNK_LOG_DIR:-/home/bot/asm-worker-chunk-logs}"
SPEC="$LOG_DIR/production.json"

health_ok() {
  curl -sf -m 3 -o /dev/null "$HEALTH_URL"
}

restore_live() {
  if health_ok; then
    echo "port 8080 is healthy"
    return 0
  fi
  if [[ ! -f "$SPEC" ]]; then
    echo "port 8080 is down and no captured server was saved" >&2
    return 1
  fi
  echo "restoring port 8080"
  flock -u 9 2>/dev/null || true
  nohup /usr/bin/flock -n -F "$LOCK" \
    python3 "$HOST_CTL" launch "$SPEC" >/dev/null 2>&1 &
  local _attempt
  for _attempt in $(seq 1 90); do
    if health_ok; then
      echo "port 8080 is healthy"
      return 0
    fi
    sleep 1
  done
  echo "port 8080 did not return" >&2
  return 1
}

if [[ ! -x "$WORKER_BIN" ]]; then
  echo "A built worker is required" >&2
  exit 1
fi
mkdir -p "$LOG_DIR"
python3 "$HOST_CTL" capture > "$SPEC"
trap restore_live EXIT
exec 9>"$LOCK"
holder="$(python3 "$HOST_CTL" lock-pid "$LOCK" || true)"
if [[ -n "$holder" ]]; then
  echo "stopping the live server on port 8080"
  python3 "$HOST_CTL" stop "$holder"
fi
if ! flock -w 30 9; then
  echo "service lock busy" >&2
  exit 1
fi
PYTHONPATH="$EVAL_DIR" python3 -c \
  'import host_ctl; host_ctl.wait_until_gpus_idle(2048, attempts=90)'

python3 - "$WORKER_BIN" "$MODEL" "$PLE" "$LOG_DIR" <<'PY'
import os, struct, subprocess, sys
from pathlib import Path

worker, model, ple, log_dir = sys.argv[1:]

def request(length):
    tokens = [0x80000000 | (100 + i % 1000) for i in range(length)]
    words = [0x80000001, *tokens, 0, 1, 1]
    return struct.pack(f"<{len(words)}I", *words)

def run_case(name, lengths):
    payload = b"".join(request(length) for length in lengths)
    completed = subprocess.run(
        [worker, model, ple, "--dual-gpu"],
        input=payload,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env={**os.environ, "ASM_MOE_V1": "0"},
        timeout=600,
    )
    Path(log_dir, f"{name}-stderr.txt").write_bytes(completed.stderr)
    Path(log_dir, f"{name}-stdout.bin").write_bytes(completed.stdout)
    Path(log_dir, f"{name}-exit.txt").write_text(
        f"returncode={completed.returncode}\nstdout_bytes={len(completed.stdout)}\n"
    )
    print(f"=== {name} lengths={lengths} returncode={completed.returncode} ===")
    print(completed.stderr.decode(errors="replace"))
    return completed.returncode

# Resize before any prompt is read, then a same-size second request, then
# the original 4096 -> 8192 path that has been crashing.
codes = [
    run_case("first-8192", (8192,)),
    run_case("twice-4096", (4096, 4096)),
    run_case("resize-after-4096", (4096, 8192)),
]
raise SystemExit(0 if all(code == 0 for code in codes) else 1)
PY
echo "worker chunk probe finished"
