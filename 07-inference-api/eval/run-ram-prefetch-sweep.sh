#!/usr/bin/env bash
# Sweep decode RAM prefetch on a live-shaped Q4 turn.
# Production is restored before exit. This does not deploy.
set -euo pipefail

EVAL_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_ROOT="$(cd "$EVAL_DIR/../.." && pwd)"
MODEL="${ASM_MODEL:-/data/models/flash.TFLbiB/flash-next.asmbin}"
PLE="${ASM_PLE:-/home/bot/models/flash-next.asmbin.ple.bin}"
LOCK="${ASM_SERVICE_LOCK:-/home/bot/.local/llm-api/service.lock}"
PAUSE="${ASM_WORKER_PAUSE:-/home/bot/.local/llm-api/worker.pause}"
HEALTH_URL="${ASM_HEALTH_URL:-http://127.0.0.1:8080/health}"
READY_URL="${ASM_READY_URL:-http://127.0.0.1:8080/ready}"
LOG_DIR="${ASM_RAM_SWEEP_LOG_DIR:-/home/bot/asm-ram-sweep/logs}"
BIN="${ASM_LOOKAHEAD_BIN:-$REPO_ROOT/06a-qwen3.8-flash-next-cuda/build/layered-overlap/flash-next-lookahead}"
TOKEN_FILE="$LOG_DIR/live.tokens"
SPEC="$LOG_DIR/production.json"
HOST_CTL="$EVAL_DIR/host_ctl.py"
GENERATE="${ASM_LIVE_GENERATE:-2048}"
CONTEXT="${ASM_LIVE_CONTEXT:-131072}"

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

run_case() {
  local label="$1" decay="$2" cap="$3" lookahead="$4" heat="$5"
  echo "sweep $label decay=$decay cap=$cap lookahead=$lookahead heat=$heat"
  PYTHONPATH="$EVAL_DIR" python3 "$EVAL_DIR/ram_prefetch_run.py" \
    --binary "$BIN" --model "$MODEL" --ple "$PLE" \
    --token-file "$TOKEN_FILE" --cached "$CACHED" --generate "$GENERATE" \
    --context "$CONTEXT" --label "$label" \
    --decay "$decay" --cap "$cap" --lookahead "$lookahead" --heat "$heat" \
    --log "$LOG_DIR/${label}.log" --out "$LOG_DIR/${label}.json" \
    ${RESTORE:+--restore "$RESTORE"}
}

python3 "$HOST_CTL" capture > "$SPEC"
trap restore_live EXIT
python3 "$EVAL_DIR/gpu_pause_guard.py"
holder="$(python3 "$HOST_CTL" lock-pid "$LOCK" || true)"
if [[ -n "$holder" ]]; then
  printf "ram-sweep\n" > "$PAUSE"
  python3 "$HOST_CTL" stop-workers "$holder"
fi
PYTHONPATH="$EVAL_DIR" python3 -c "import host_ctl; host_ctl.wait_until_gpus_idle(2048, attempts=90)"

PYTHONPATH="$EVAL_DIR" python3 "$EVAL_DIR/live_lookahead.py" \
  --model "$MODEL" --ple "$PLE" --token-file "$TOKEN_FILE" \
  --generate "$GENERATE" | tee "$LOG_DIR/live-prepare.json"

RESTORE="$(python3 -c "import json; print(json.load(open('$LOG_DIR/live-prepare.json')).get('restore_checkpoint') or '')")"
CACHED="$(python3 -c "import json; print(json.load(open('$LOG_DIR/live-prepare.json'))['cached'])")"

mapfile -t CASES < <(PYTHONPATH="$EVAL_DIR" python3 -c "
import json
from ram_prefetch_sweep import ofat_cases
for case in ofat_cases():
    print(case['label'], case['decay'], case['cap'], case['lookahead'], case['heat'])
")

for row in "${CASES[@]}"; do
  read -r label decay cap lookahead heat <<<"$row"
  run_case "$label" "$decay" "$cap" "$lookahead" "$heat"
done

WINNER="$(PYTHONPATH="$EVAL_DIR" python3 "$EVAL_DIR/ram_prefetch_sweep.py" --score-dir "$LOG_DIR")"
echo "$WINNER" | tee "$LOG_DIR/ofat.json"
WIN_LABEL="$(python3 -c "import json,sys; print(json.load(sys.stdin)['winner']['label'])" <<<"$WINNER")"
if [[ "$WIN_LABEL" != "baseline" ]]; then
  WIN_JSON="$LOG_DIR/${WIN_LABEL}.json"
  W_DECAY="$(python3 -c "import json; print(json.load(open('$WIN_JSON'))['decay'])")"
  W_CAP="$(python3 -c "import json; print(json.load(open('$WIN_JSON'))['cap'])")"
  W_LOOK="$(python3 -c "import json; print(json.load(open('$WIN_JSON'))['lookahead'])")"
  W_HEAT="$(python3 -c "import json; print(json.load(open('$WIN_JSON'))['heat'])")"
  run_case "ab-winner-first" "$W_DECAY" "$W_CAP" "$W_LOOK" "$W_HEAT"
  run_case "ab-baseline-second" 64 64 1 1
  run_case "ab-baseline-first" 64 64 1 1
  run_case "ab-winner-second" "$W_DECAY" "$W_CAP" "$W_LOOK" "$W_HEAT"
fi

restore_live
trap - EXIT
echo RAM_SWEEP_DONE
