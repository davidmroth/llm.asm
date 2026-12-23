#!/usr/bin/env bash
# Hold the tested candidate worker on port 18080 until the 23-task score
# finishes, then restore production. This does not deploy.
set -euo pipefail

LOCK="${ASM_SERVICE_LOCK:-/home/bot/.local/llm-api/service.lock}"
HEALTH_PROD="${ASM_HEALTH_URL:-http://127.0.0.1:8080/health}"
HEALTH_CAND="${ASM_CANDIDATE_HEALTH_URL:-http://127.0.0.1:18080/health}"
HOST_CTL="${ASM_HOST_CTL:-/home/bot/asm-prefill-fix.ARqWoYrQ/07-inference-api/eval/host_ctl.py}"
WORKER="${ASM_CANDIDATE_WORKER:-/home/bot/asm-prefill-fix.ARqWoYrQ/06a-qwen3.8-flash-next-cuda/build/layered-overlap/flash-next-worker}"
LOG_DIR="${ASM_CANDIDATE_EDIT_LOG_DIR:-/home/bot/asm-prefill-fix.ARqWoYrQ/edits}"
DONE_FLAG="$LOG_DIR/score.done"
WAIT_SECONDS="${ASM_CANDIDATE_EDIT_WAIT:-2400}"
PROD_SPEC="$LOG_DIR/production.json"
CAND_SPEC="$LOG_DIR/candidate.json"

health_ok() {
  curl -sf -m 3 -o /dev/null "$1"
}

restore_live() {
  if health_ok "$HEALTH_PROD"; then
    echo "port 8080 is healthy"
    return 0
  fi
  if [[ ! -f "$PROD_SPEC" ]]; then
    echo "port 8080 is down and no captured server was saved" >&2
    return 1
  fi
  echo "restoring port 8080"
  local holder
  holder="$(python3 "$HOST_CTL" lock-pid "$LOCK" || true)"
  if [[ -n "$holder" ]]; then
    python3 "$HOST_CTL" stop "$holder" || true
  fi
  flock -u 9 2>/dev/null || true
  nohup /usr/bin/flock -n -F "$LOCK" \
    python3 "$HOST_CTL" launch "$PROD_SPEC" >/dev/null 2>&1 &
  local _attempt
  for _attempt in $(seq 1 90); do
    if health_ok "$HEALTH_PROD"; then
      echo "port 8080 is healthy"
      return 0
    fi
    sleep 1
  done
  echo "port 8080 did not return" >&2
  return 1
}

if [[ ! -x "$WORKER" ]]; then
  echo "tested candidate worker is missing" >&2
  exit 1
fi
mkdir -p "$LOG_DIR"
rm -f "$DONE_FLAG"
python3 "$HOST_CTL" capture > "$PROD_SPEC"
python3 - "$PROD_SPEC" "$CAND_SPEC" "$WORKER" <<'PY'
import json, sys
prod_path, cand_path, worker = sys.argv[1:]
spec = json.load(open(prod_path))
spec.pop("pid", None)
argv = list(spec["argv"])
if len(argv) < 2 or "--dual-gpu" not in argv:
    raise SystemExit("live inference-api is not the dual-gpu command")
argv[1] = worker
spec["argv"] = argv
spec["env"]["PORT"] = "18080"
spec["wait_for_gpu_below_mib"] = 2048
json.dump(spec, open(cand_path, "w"))
PY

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
PYTHONPATH="$(dirname "$HOST_CTL")" python3 -c \
  'import host_ctl; host_ctl.wait_until_gpus_idle(2048, attempts=90)'

echo "starting candidate on port 18080"
flock -u 9
nohup /usr/bin/flock -n -F "$LOCK" \
  python3 "$HOST_CTL" launch "$CAND_SPEC" >"$LOG_DIR/candidate-server.log" 2>&1 &
for _attempt in $(seq 1 90); do
  if health_ok "$HEALTH_CAND"; then
    echo "port 18080 is healthy"
    break
  fi
  sleep 1
done
if ! health_ok "$HEALTH_CAND"; then
  echo "candidate port 18080 did not become healthy" >&2
  exit 1
fi

echo "waiting for the 23-task score"
for _attempt in $(seq 1 "$WAIT_SECONDS"); do
  if [[ -f "$DONE_FLAG" ]]; then
    echo "score finished"
    exit 0
  fi
  sleep 1
done
echo "timed out waiting for the 23-task score" >&2
exit 1
