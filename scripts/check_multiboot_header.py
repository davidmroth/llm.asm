#!/usr/bin/env python3
"""Fail the ISO build unless GRUB can see a linear-framebuffer Multiboot header."""

import struct
import sys

MULTIBOOT_SEARCH = 8192
HEADER_MAGIC = 0x1BADB002
FLAG_VIDEO_MODE = 0x00000004
MODE_LINEAR = 0


def checksum_ok(magic, flags, checksum):
    return ((magic + flags + checksum) & 0xFFFFFFFF) == 0


def find_header(blob):
    window = blob[:MULTIBOOT_SEARCH]
    limit = len(window) - 48
    for offset in range(0, limit + 1, 4):
        magic, flags, checksum = struct.unpack_from("<III", window, offset)
        if magic != HEADER_MAGIC or not checksum_ok(magic, flags, checksum):
            continue
        mode_type, width, height, depth = struct.unpack_from("<IIII", window, offset + 32)
        return offset, flags, mode_type, width, height, depth
    return None


def main(argv):
    if len(argv) != 2:
        print("usage: check_multiboot_header.py <kernel.elf>", file=sys.stderr)
        return 2
    with open(argv[1], "rb") as kernel:
        blob = kernel.read(MULTIBOOT_SEARCH)
    found = find_header(blob)
    if found is None:
        print(
            "error: no Multiboot header in the first 8192 bytes; "
            "GRUB will not request a framebuffer",
            file=sys.stderr,
        )
        return 1
    offset, flags, mode_type, width, height, depth = found
    if (flags & FLAG_VIDEO_MODE) == 0:
        print(
            f"error: header at {offset} has flags {flags:#x} without VIDEO_MODE; "
            "EFI GRUB prints 'no console will be available to OS'",
            file=sys.stderr,
        )
        return 1
    if mode_type != MODE_LINEAR:
        print(
            f"error: header at {offset} has mode_type {mode_type}, not a linear framebuffer",
            file=sys.stderr,
        )
        return 1
    print(
        f"multiboot header ok: offset {offset}, flags {flags:#x}, "
        f"mode {width}x{height}x{depth}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
