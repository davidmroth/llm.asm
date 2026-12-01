#!/usr/bin/env bash
# Build build/asm-llm-os.iso.
# The Docker daemon on this Mac cannot mount the project directory, so the
# image is built from the build context and the ISO is exported to the client.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

OUT_DIR="${OUT_DIR:-${ROOT}/build/iso-out}"
ISO="${ISO:-${ROOT}/build/asm-llm-os.iso}"

rm -rf "$OUT_DIR"
mkdir -p "$OUT_DIR" "$(dirname "$ISO")"

echo "[docker] building linux/amd64 ISO (weight export uses the host CPU)"
docker build \
    --platform linux/amd64 \
    --progress=plain \
    -f docker/Dockerfile \
    --target artifact \
    --output "type=local,dest=${OUT_DIR}" \
    .

if [[ ! -f "${OUT_DIR}/asm-llm-os.iso" ]]; then
    echo "error: Docker export did not produce asm-llm-os.iso" >&2
    exit 1
fi

mv "${OUT_DIR}/asm-llm-os.iso" "$ISO"
rmdir "$OUT_DIR"
ls -lh "$ISO"
