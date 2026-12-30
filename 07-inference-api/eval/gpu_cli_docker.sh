#!/usr/bin/env bash
# ASM_GPU_BIN adapter for run-gpu-check.sh. Run an isolated candidate from
# a Docker build volume without placing it in the production release tree.
set -euo pipefail
: "${ASM_BUILD_VOLUME:?Specify the Docker volume containing the CLI}"
: "${ASM_BUILD_VARIANT:?Specify the candidate directory in the build volume}"
case "$ASM_BUILD_VARIANT" in
    wide|lru|cache) ;;
    *) echo "Unknown prefill candidate: $ASM_BUILD_VARIANT" >&2; exit 64 ;;
esac
models="${ASM_MODEL_DIR:-$HOME/models}"
exec docker run --rm --network none --gpus all --user "$(id -u):$(id -g)" \
    --mount "type=volume,src=$ASM_BUILD_VOLUME,dst=/src,readonly" \
    --mount "type=bind,src=$models,dst=$models,readonly" \
    rust:1-bookworm timeout --kill-after=5 300 \
    "/src/$ASM_BUILD_VARIANT/flash-next-gpu" "$@"
