# syntax=docker/dockerfile:1
# Weight export runs on the builder's own CPU (BUILDPLATFORM).
# The ISO stage is linux/amd64 because grub-pc-bin ships only for that arch.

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

FROM --platform=linux/amd64 ubuntu:24.04 AS iso

ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        bash \
        binutils \
        ca-certificates \
        grub-common \
        grub-efi-amd64-bin \
        grub-pc-bin \
        make \
        mtools \
        nasm \
        python3 \
        xorriso \
    && rm -rf /var/lib/apt/lists/* \
    && test -d /usr/lib/grub/i386-pc \
    && test -d /usr/lib/grub/x86_64-efi

WORKDIR /src
COPY Makefile Makefile
COPY scripts/mkiso.sh scripts/mkiso.sh
COPY scripts/check_multiboot_header.py scripts/check_multiboot_header.py
COPY shared shared
COPY 02-baremetal-os 02-baremetal-os
COPY --from=export /src/models/qwen3-0.6b-q8_0.asmbin models/qwen3-0.6b-q8_0.asmbin

RUN make keymap-check \
    && make os-iso MODEL=models/qwen3-0.6b-q8_0.asmbin \
    && xorriso -indev build/asm-llm-os.iso -report_el_torito plain \
    && ls -lh build/asm-llm-os.iso

FROM scratch AS artifact
COPY --from=iso /src/build/asm-llm-os.iso /asm-llm-os.iso
