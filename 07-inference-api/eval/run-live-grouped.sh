#!/usr/bin/env bash
# Restore a live chat prefix and score grouped Q4 against serial decode.
# Speed counts only when every token matches and context is live-shaped.
# Production is restored before the script exits. This does not deploy.
set -euo pipefail

EVAL_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_ROOT="$(cd "$EVAL_DIR/../.." && pwd)"
MODEL="${ASM_MODEL:-/data/models/flash.TFLbiB/flash-next.asmbin}"
PLE="${ASM_PLE:-/home/bot/models/flash-next.asmbin.ple.bin}"
LOCK="${ASM_SERVICE_LOCK:-/home/bot/.local/llm-api/service.lock}"
PAUSE="${ASM_WORKER_PAUSE:-/home/bot/.local/llm-api/worker.pause}"
HEALTH_URL="${ASM_HEALTH_URL:-http://127.0.0.1:8080/health}"
READY_URL="${ASM_READY_URL:-http://127.0.0.1:8080/ready}"
LOG_DIR="${ASM_LIVE_GROUPED_LOG_DIR:-/home/bot/asm-live-grouped/logs}"
BIN="${ASM_LOOKAHEAD_BIN:-$REPO_ROOT/06a-qwen3.8-flash-next-cuda/build/layered-overlap/flash-next-lookahead}"
TOKEN_FILE="${ASM_LIVE_TOKEN_FILE:-$LOG_DIR/live.tokens}"
SNAP="${ASM_LIVE_DECODE_SNAP:-$LOG_DIR/live-decode.snap}"
SPEC="$LOG_DIR/production.json"
LOG="$LOG_DIR/live-grouped.log"
GENERATE="${ASM_LIVE_GENERATE:-2048}"
CONTEXT="${ASM_LIVE_CONTEXT:-131072}"
HOST_CTL="$EVAL_DIR/host_ctl.py"

mkdir -p "$LOG_DIR"

restore_live() {
  rm -f "$PAUSE"
  if curl -sf -m 3 -o /dev/null "$HEALTH_URL"; then
    for _ in $(seq 1 90); do
      if curl -sf -m 3 -o /dev/null "$READY_URL"; then
        echo "worker is ready"
        return 0
      fi
      sleep 1
    done
  fi
  echo "restoring port 8080"
  nohup /usr/bin/flock -n -F "$LOCK" python3 "$HOST_CTL" launch "$SPEC" >/dev/null 2>&1 &
  for _ in $(seq 1 90); do
    if curl -sf -m 3 -o /dev/null "$HEALTH_URL"; then
      echo "port 8080 is healthy"
      return 0
    fi
    sleep 1
  done
  echo "restore failed" >&2
  return 1
}

python3 "$HOST_CTL" capture > "$SPEC"
trap restore_live EXIT
ASM_ALLOW_LIVE_PAUSE=1 python3 "$EVAL_DIR/gpu_pause_guard.py"
holder="$(python3 "$HOST_CTL" lock-pid "$LOCK" || true)"
if [[ -n "$holder" ]]; then
  printf "live-grouped\n" > "$PAUSE"
  python3 "$HOST_CTL" stop-workers "$holder"
fi
PYTHONPATH="$EVAL_DIR" python3 -c "import host_ctl; host_ctl.wait_until_gpus_idle(2048, attempts=90)"

python3 "$EVAL_DIR/live_lookahead.py" \
  --model "$MODEL" --ple "$PLE" --token-file "$TOKEN_FILE" \
  --generate "$GENERATE" | tee "$LOG_DIR/live-prepare.json"

RESTORE="$(python3 -c "import json; print(json.load(open('$LOG_DIR/live-prepare.json')).get('restore_checkpoint') or '')")"
CACHED="$(python3 -c "import json; print(json.load(open('$LOG_DIR/live-prepare.json'))['cached'])")"
PROMPT="$(python3 -c "import json; print(json.load(open('$LOG_DIR/live-prepare.json'))['prompt_tokens'])")"

ARGS=( -m "$MODEL" --ple "$PLE" --dual-gpu -c "$CONTEXT"
       --token-file "$TOKEN_FILE" --grouped-lookahead -n "$GENERATE" )
if [[ -n "$RESTORE" ]]; then
  ARGS+=( --restore-checkpoint "$RESTORE" --cached "$CACHED" )
  echo "restoring live prefix $CACHED from $RESTORE"
else
  echo "no checkpoint at cached depth $CACHED; prefilling the saved live tokens"
fi

export ASM_LIVE_DECODE_SNAP="$SNAP"
timeout --kill-after=30 "${ASM_LIVE_GROUPED_TIMEOUT:-3600}" \
  "$BIN" "${ARGS[@]}" >"$LOG" 2>&1
grep -E "Cold token|First token|Prefill|Expert lookahead mode=" "$LOG" || true
python3 "$EVAL_DIR/grouped_decode_gate.py" --check-log "$LOG" --context "$PROMPT"
restore_live
trap - EXIT
echo LIVE_GROUPED_DONE
