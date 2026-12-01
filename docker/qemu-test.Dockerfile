# syntax=docker/dockerfile:1
# Boots the bare-metal kernel in QEMU and types on emulated USB and PS/2
# keyboards (02-baremetal-os/input/keyboard_qemu_test.py).
#
#   export  - Qwen3 weights (same instructions as docker/Dockerfile, so the
#             layer cache is shared and the download is not repeated)
#   kernel  - linux/amd64 assemble + host unit tests
#   qemu    - QEMU on the builder's own CPU; x86-64 is emulated in software

FROM --platform=$BUILDPLATFORM python:3.12-slim-bookworm AS export

ENV PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    HF_HUB_DISABLE_TELEMETRY=1 \
    HF_HUB_DISABLE_XET=1

RUN pip install --no-cache-dir "numpy>=1.26" "huggingface_hub>=0.26"

WORKDIR /src
COPY scripts/export_weights.py scripts/export_weights.py
COPY docker/fetch_qwen.py docker/fetch_qwen.py
RUN python3 docker/fetch_qwen.py models/qwen3-0.6b-bf16 \
    && python3 scripts/export_weights.py \
        --model-dir models/qwen3-0.6b-bf16 \
        --out models/qwen3-0.6b-q8_0.asmbin \
        --scale-dtype fp16 \
    && ls -lh models/qwen3-0.6b-q8_0.asmbin

FROM --platform=linux/amd64 ubuntu:24.04 AS kernel

ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update \
    && apt-get install -y --no-install-recommends nasm binutils make \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /src
COPY Makefile Makefile
COPY shared shared
COPY 02-baremetal-os 02-baremetal-os

RUN make keymap-check && make os

FROM --platform=$BUILDPLATFORM ubuntu:24.04 AS qemu

ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update \
    && apt-get install -y --no-install-recommends qemu-system-x86 python3 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /test
COPY --from=export /src/models/qwen3-0.6b-q8_0.asmbin /test/model.asmbin
COPY --from=kernel /src/build/asm-llm-os.elf /test/asm-llm-os.elf
COPY 02-baremetal-os/input/keyboard_qemu_test.py /test/keyboard_qemu_test.py

ENTRYPOINT ["python3", "/test/keyboard_qemu_test.py", \
            "--kernel", "/test/asm-llm-os.elf", "--model", "/test/model.asmbin"]
