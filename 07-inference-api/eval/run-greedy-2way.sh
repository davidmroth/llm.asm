#!/usr/bin/env bash
# On-demand 2-way 23-task greedy edit benchmark.
#
# Scores the live Flash Next service, then a worker built from this tree,
# and fails if the new worker loses any exact pass. Production is restored
# on the way out. See QUALITY.md for the recorded runs and the other checks.
#
# The candidate build is layered prefill with specialist-upload overlap.
# Override with ASM_EVAL_PREFILL and ASM_EVAL_OVERLAP.
set -euo pipefail

CONTAINER="${ASM_EVAL_CONTAINER:-dev-env}"
GPU_HOST="${ASM_GPU_HOST:-ai.home.arpa}"
SSH_USER="${ASM_SSH_USER:-bot}"
SSH_KEY="${ASM_SSH_KEY:-/home/davidroth/.ssh/id_rsa}"
KNOWN_HOSTS="${ASM_KNOWN_HOSTS:-/tmp/known_hosts}"
MODEL="${ASM_EVAL_MODEL:-qwen3.8-flash-next}"
PROD_PORT="${ASM_PROD_PORT:-8080}"
CANDIDATE_PORT="${ASM_CANDIDATE_PORT:-18080}"
LOCK_PATH="${ASM_SERVICE_LOCK:-/home/bot/.local/llm-api/service.lock}"
OUT_DIR="${ASM_EVAL_OUT_DIR:-/tmp/asm-eval-runs}"
REMOTE_DIR="${ASM_QUALITY_DIR:-/tmp/asm-quality}"
REMOTE_SRC="${ASM_QUALITY_SRC:-/tmp/asm-quality-src}"
CANDIDATE_PREFILL="${ASM_EVAL_PREFILL:-layered}"
CANDIDATE_OVERLAP="${ASM_EVAL_OVERLAP:-1}"
EVAL_REMOTE="${ASM_EVAL_REMOTE:-/Users/davidroth/development/projects/asm/07-inference-api/eval}"

REPO_ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
EVAL_DIR="$REPO_ROOT/07-inference-api/eval"
candidate_build_dir() {
  if [[ "$CANDIDATE_OVERLAP" == "1" && -n "$CANDIDATE_PREFILL" && "$CANDIDATE_PREFILL" != "stream" ]]; then
    echo "build/${CANDIDATE_PREFILL}-overlap"
  elif [[ "$CANDIDATE_OVERLAP" == "1" ]]; then
    echo "build/overlap"
  elif [[ -n "$CANDIDATE_PREFILL" ]]; then
    echo "build/${CANDIDATE_PREFILL}"
  else
    echo "build"
  fi
}
CANDIDATE_WORKER="$REMOTE_SRC/06a-qwen3.8-flash-next-cuda/$(candidate_build_dir)/flash-next-worker"
WORK_DIR="$(mktemp -d)"
SWAPPED=0

usage() {
  echo "usage: $0 [--preflight]" >&2
  echo "Runs the 23-task greedy comparison. --preflight checks the host and exits." >&2
}

install_ssh() {
  if [[ -z "${ASM_BOT_PASSWORD:-}" ]]; then
    return 0
  fi
  docker exec -i "$CONTAINER" bash -s <<EOF
set -euo pipefail
cat > /tmp/asm-bot-ssh <<'WRAPPER'
#!/bin/bash
set -euo pipefail
export SSHPASS="\$ASM_BOT_PASSWORD"
exec sshpass -e ssh \\
  -o StrictHostKeyChecking=yes \\
  -o UserKnownHostsFile=${KNOWN_HOSTS} \\
  -o PreferredAuthentications=password \\
  -o PubkeyAuthentication=no \\
  -o ConnectTimeout=20 \\
  ${SSH_USER}@${GPU_HOST} "\$@"
WRAPPER
chmod 700 /tmp/asm-bot-ssh
EOF
}

remote() {
  if [[ -n "${ASM_BOT_PASSWORD:-}" ]]; then
    docker exec -e ASM_BOT_PASSWORD -i "$CONTAINER" /tmp/asm-bot-ssh "$@"
    return
  fi
  docker exec -i "$CONTAINER" ssh \
    -o BatchMode=yes -o ConnectTimeout=10 \
    -i "$SSH_KEY" "${SSH_USER}@${GPU_HOST}" "$@"
}

health_code() {
  local port="$1"
  remote curl -s -o /dev/null -w "%{http_code}" --max-time 5 \
    "http://127.0.0.1:${port}/v1/models" || true
}

newest_run() {
  docker exec "$CONTAINER" bash -lc "ls -1dt ${OUT_DIR}/run-* 2>/dev/null | head -1" || true
}

install_host_ctl() {
  remote "mkdir -p '$REMOTE_DIR'"
  remote "cat > '$REMOTE_DIR/host_ctl.py'" < "$EVAL_DIR/host_ctl.py"
}

capture_live_server() {
  remote python3 "$REMOTE_DIR/host_ctl.py" capture > "$WORK_DIR/live.json"
  docker exec -i "$CONTAINER" python3 -c '
import json, sys
spec = json.load(sys.stdin)
spec.pop("pid", None)
spec["wait_for_gpu_below_mib"] = 2048
json.dump(spec, sys.stdout)
' < "$WORK_DIR/live.json" > "$WORK_DIR/production.json"
  docker exec -i "$CONTAINER" python3 -c '
import json, sys
worker, port = sys.argv[1], sys.argv[2]
spec = json.load(sys.stdin)
argv = list(spec["argv"])
if len(argv) < 2 or "--dual-gpu" not in argv:
    raise SystemExit("live inference-api is not the dual-gpu command")
argv[1] = worker
spec["argv"] = argv
spec["env"]["PORT"] = port
spec["wait_for_gpu_below_mib"] = 2048
spec.pop("pid", None)
json.dump(spec, sys.stdout)
' "$CANDIDATE_WORKER" "$CANDIDATE_PORT" < "$WORK_DIR/live.json" > "$WORK_DIR/candidate.json"
}

upload_spec() {
  local name="$1"
  remote "cat > '$REMOTE_DIR/${name}.json'" < "$WORK_DIR/${name}.json"
}

build_candidate() {
  echo "building candidate worker from $REPO_ROOT"
  tar -C "$REPO_ROOT" -czf - --exclude build --exclude .git \
    06a-qwen3.8-flash-next-cuda shared \
    | remote "rm -rf '$REMOTE_SRC' && mkdir -p '$REMOTE_SRC' && tar -xzf - -C '$REMOTE_SRC' && make -C '$REMOTE_SRC/06a-qwen3.8-flash-next-cuda' PREFILL='${CANDIDATE_PREFILL}' OVERLAP='${CANDIDATE_OVERLAP}' worker"
}

start_locked() {
  local spec_name="$1"
  local log_name="$2"
  # One remote shell command. OpenSSH joins separate arguments and would
  # otherwise run `setsid` with no program.
  local cmd="setsid -- flock -F ${LOCK_PATH} python3 ${REMOTE_DIR}/host_ctl.py launch ${REMOTE_DIR}/${spec_name}.json </dev/null >/home/${SSH_USER}/${log_name} 2>&1 & echo started"
  if [[ -n "${ASM_BOT_PASSWORD:-}" ]]; then
    docker exec -e ASM_BOT_PASSWORD -i "$CONTAINER" /tmp/asm-bot-ssh "$cmd" </dev/null
    return
  fi
  remote bash -lc "$cmd"
}

stop_lock_holder_if_candidate() {
  local holder cmd
  holder="$(remote python3 "$REMOTE_DIR/host_ctl.py" lock-pid "$LOCK_PATH" || true)"
  if [[ -z "$holder" ]]; then
    return 0
  fi
  cmd="$(remote python3 "$REMOTE_DIR/host_ctl.py" cmdline "$holder")"
  if [[ "$cmd" == *"$CANDIDATE_WORKER"* || "$cmd" == *candidate.json* ]]; then
    remote python3 "$REMOTE_DIR/host_ctl.py" stop "$holder"
  fi
}

wait_for_health() {
  local port="$1"
  local attempt code
  for attempt in $(seq 1 40); do
    code="$(health_code "$port")"
    if [[ "$code" == "200" ]]; then
      echo "port ${port} is healthy"
      return 0
    fi
    sleep 3
  done
  echo "port ${port} returned ${code:-none}" >&2
  return 1
}

restore_production() {
  echo "restoring production on port ${PROD_PORT}"
  upload_spec production
  start_locked production asm-quality-production.log
  sleep 1
  stop_lock_holder_if_candidate
  wait_for_health "$PROD_PORT"
}

score_port() {
  local label="$1"
  local port="$2"
  local outfile="$3"
  local previous current count pid last="" score_status=0
  previous="$(newest_run)"
  echo "scoring ${label} at http://${GPU_HOST}:${port} (about 15 minutes)"
  docker exec "$CONTAINER" python3 -u "$EVAL_REMOTE/run.py" \
    --eval-dir "$EVAL_REMOTE" --out-dir "$OUT_DIR" \
    score --target "http://${GPU_HOST}:${port}" --allow-idle-prod \
    --regime greedy --model "$MODEL" > "$outfile" &
  pid=$!
  while kill -0 "$pid" 2>/dev/null; do
    current="$(newest_run)"
    if [[ -n "$current" && "$current" != "$previous" ]]; then
      count="$(docker exec "$CONTAINER" bash -lc "wc -l < '$current/trials.jsonl' 2>/dev/null || echo 0")"
      count="${count//[[:space:]]/}"
      if [[ "$count" != "$last" ]]; then
        echo "  ${label}: ${count} trials"
        last="$count"
      fi
    fi
    sleep 20
  done
  wait "$pid" || score_status=$?
  docker exec -i "$CONTAINER" python3 -c '
import json, sys
report = json.load(sys.stdin)
card = report.get("scorecard") or {}
if not report.get("run_dir") or card.get("completed_trials") != card.get("expected_trials"):
    raise SystemExit(report.get("summary") or "incomplete score")
print(report["summary"])
' < "$outfile"
  if [[ "$score_status" -gt 2 ]]; then
    return "$score_status"
  fi
}

swap_in_candidate() {
  upload_spec candidate
  start_locked candidate asm-quality-candidate.log
  sleep 1
  SWAPPED=1
  local holder
  holder="$(remote python3 "$REMOTE_DIR/host_ctl.py" lock-pid "$LOCK_PATH")"
  remote python3 "$REMOTE_DIR/host_ctl.py" stop "$holder"
  wait_for_health "$CANDIDATE_PORT"
}

finish() {
  local status=$?
  trap - EXIT
  if [[ "$SWAPPED" == 1 ]]; then
    restore_production || status=2
  fi
  rm -rf "$WORK_DIR"
  exit "$status"
}

main() {
  local mode="${1:-}"
  trap finish EXIT
  if [[ "$mode" == "-h" || "$mode" == "--help" ]]; then
    usage
    exit 0
  fi
  if [[ -n "$mode" && "$mode" != "--preflight" ]]; then
    usage
    exit 64
  fi
  install_ssh
  install_host_ctl
  capture_live_server
  local live_code
  live_code="$(health_code "$PROD_PORT")"
  if [[ "$live_code" != "200" ]]; then
    echo "production port ${PROD_PORT} returned ${live_code}" >&2
    exit 2
  fi
  echo "live server is healthy; worker: $(docker exec -i "$CONTAINER" python3 -c 'import json,sys; print(json.load(sys.stdin)["argv"][1])' < "$WORK_DIR/live.json")"
  if [[ "$mode" == "--preflight" ]]; then
    echo "preflight passed"
    exit 0
  fi
  build_candidate
  score_port serial "$PROD_PORT" "$WORK_DIR/serial.json"
  swap_in_candidate
  score_port candidate "$CANDIDATE_PORT" "$WORK_DIR/candidate.json"
  local baseline candidate
  baseline="$(docker exec -i "$CONTAINER" python3 -c 'import json,sys; print(json.load(sys.stdin)["run_dir"])' < "$WORK_DIR/serial.json")"
  candidate="$(docker exec -i "$CONTAINER" python3 -c 'import json,sys; print(json.load(sys.stdin)["run_dir"])' < "$WORK_DIR/candidate.json")"
  echo "comparing $baseline against $candidate"
  docker exec "$CONTAINER" python3 -u "$EVAL_REMOTE/run.py" \
    --eval-dir "$EVAL_REMOTE" --out-dir "$OUT_DIR" \
    compare --baseline "$baseline" --candidate "$candidate" > "$WORK_DIR/compare.json" || true
  docker exec -i "$CONTAINER" python3 -c '
import json, sys
sys.path.insert(0, sys.argv[1])
from harness.scorer import quality_gate_failures
report = json.load(sys.stdin)
failures = quality_gate_failures(report["details"])
print(report["summary"])
for item in failures:
    print(item)
sys.exit(1 if failures else 0)
' "$EVAL_REMOTE" < "$WORK_DIR/compare.json"
}

main "$@"
