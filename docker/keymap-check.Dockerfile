# Fast linux/amd64 assemble of the keymap tests and the bare-metal kernel.
# The ISO image is produced by docker/Dockerfile.

FROM --platform=linux/amd64 ubuntu:24.04

ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update \
    && apt-get install -y --no-install-recommends nasm binutils make \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /src
COPY Makefile Makefile
COPY shared shared
COPY 02-baremetal-os 02-baremetal-os

RUN make keymap-check && make os
