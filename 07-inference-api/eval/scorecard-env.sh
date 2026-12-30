# Shared scorecard runner environment. Source this from suite scripts.
# Works from the development Mac paths and from the inference host.

SCRIPT_EVAL="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
HOST_ROOT="$(cd "$SCRIPT_EVAL/../.." && pwd)"
CONTAINER="${ASM_EVAL_CONTAINER:-dev-env}"
SCORECARD_URL="${ASM_SCORECARD_URL:-http://127.0.0.1:8081}"

container_ready() {
  command -v docker >/dev/null 2>&1 && docker inspect "$CONTAINER" >/dev/null 2>&1
}

use_eval_container() {
  container_ready && [[ "$EVAL_PATH" == /Users/davidroth/development/projects/asm/07-inference-api/eval ]]
}

if container_ready && [[ -d /Users/davidroth/development/projects/asm/07-inference-api/eval ]]; then
  EVAL_PATH="/Users/davidroth/development/projects/asm/07-inference-api/eval"
else
  EVAL_PATH="$SCRIPT_EVAL"
fi

if [[ -n "${ASM_HOST_ROOT:-}" ]]; then
  DOCKER_ROOT="$ASM_HOST_ROOT"
elif [[ -d /host_mnt/Users/davidroth/development/projects/asm ]]; then
  DOCKER_ROOT="/host_mnt/Users/davidroth/development/projects/asm"
elif [[ -d /Users/davidroth/development/projects/asm ]]; then
  DOCKER_ROOT="/Users/davidroth/development/projects/asm"
else
  DOCKER_ROOT="$HOST_ROOT"
fi

ensure_host_cargo() {
  if command -v cargo >/dev/null 2>&1 && cargo --version >/dev/null 2>&1; then
    return 0
  fi
  local toolchain="${ASM_HOST_CARGO_BIN:-$HOME/.local/llm-api/rustup/toolchains/stable-x86_64-unknown-linux-gnu/bin}"
  if [[ -x "$toolchain/cargo" ]]; then
    export RUSTUP_HOME="${RUSTUP_HOME:-$HOME/.local/llm-api/rustup}"
    export CARGO_HOME="${CARGO_HOME:-$HOME/.local/llm-api/cargo}"
    export PATH="$toolchain:$PATH"
  fi
}

ensure_host_cargo

# The live API exports worker and vision settings for production.
# Cargo tests start fake workers and must not inherit those paths.
unset PREFIX_DISCOVERY PREFIX_ANCHORS PREFIX_ANCHOR_DIR PREFIX_CACHE PREFIX_KV_DIR PREFIX_RETENTION_HOURS
unset FLASH_NEXT_VISION_BIN FLASH_NEXT_VISION_WEIGHTS QWEN4_VISION_BIN QWEN4_VISION_WEIGHTS
unset VISION_CUDA_VISIBLE_DEVICES VISION_MAX_PIXELS
# Nested docker must use the local Pi oracle image for this machine.
unset DOCKER_DEFAULT_PLATFORM

if [[ -z "${ASM_SCORECARD_TRIGGER_ID:-}" ]]; then
  export ASM_SCORECARD_TRIGGER_ID="trigger-$(date -u +%Y%m%dT%H%M%SZ)"
  export ASM_SCORECARD_TRIGGER_STARTED_MS="$(($(date +%s) * 1000))"
fi

run_eval_python() {
  if use_eval_container; then
    docker exec \
      -e ASM_SCORECARD_URL="$SCORECARD_URL" \
      -e ASM_SCORECARD_TRIGGER_ID="${ASM_SCORECARD_TRIGGER_ID:-}" \
      -e ASM_SCORECARD_TRIGGER_SUITE_ID="${ASM_SCORECARD_TRIGGER_SUITE_ID:-}" \
      -e ASM_SCORECARD_TRIGGER_STARTED_MS="${ASM_SCORECARD_TRIGGER_STARTED_MS:-}" \
      "$CONTAINER" env -u DOCKER_DEFAULT_PLATFORM python3 "$@"
  else
    ASM_SCORECARD_URL="$SCORECARD_URL" python3 "$@"
  fi
}

run_eval_unittest() {
  local module="$1"
  if use_eval_container; then
    docker exec "$CONTAINER" bash -lc "unset DOCKER_DEFAULT_PLATFORM; cd '$EVAL_PATH' && python3 -m unittest ${module}"
  else
    (cd "$SCRIPT_EVAL" && python3 -m unittest "$module")
  fi
}

run_cargo_test() {
  local filter="$1"
  if command -v cargo >/dev/null 2>&1; then
    (cd "$HOST_ROOT/07-inference-api" && cargo test --locked "$filter" -- --exact)
  else
    docker run --rm \
      -v "$DOCKER_ROOT:/work" \
      -w /work/07-inference-api \
      rust:1-bookworm \
      bash -c "cargo test --locked ${filter} -- --exact"
  fi
}

compile_cargo_tests() {
  if command -v cargo >/dev/null 2>&1; then
    (cd "$HOST_ROOT/07-inference-api" && cargo test --locked --no-run)
  else
    docker run --rm \
      -v "$DOCKER_ROOT:/work" \
      -w /work/07-inference-api \
      rust:1-bookworm \
      bash -c "cargo test --locked --no-run"
  fi
}
