#!/usr/bin/env python3
"""Copy the kernel and model out of an existing asm-llm hybrid ISO."""

import os
import struct
import sys

SECTOR = 2048


def rock_ridge_name(blob, record_offset):
    record_length = blob[record_offset]
    name_length = blob[record_offset + 32]
    system_use = record_offset + 33 + name_length
    if name_length % 2 == 0:
        system_use += 1
    end = record_offset + record_length
    while system_use + 4 <= end:
        signature = blob[system_use: system_use + 2]
        entry_length = blob[system_use + 2]
        if entry_length < 4 or system_use + entry_length > end:
            break
        if signature == b"NM" and entry_length > 5:
            return blob[system_use + 5: system_use + entry_length].decode("latin1", "replace")
        system_use += entry_length
    return None


def collect(blob):
    primary = 16 * SECTOR
    if blob[primary + 1: primary + 6] != b"CD001":
        raise SystemExit("error: ISO has no primary volume descriptor")
    root = primary + 156
    root_extent = struct.unpack_from("<I", blob, root + 2)[0] * SECTOR
    root_size = struct.unpack_from("<I", blob, root + 10)[0]
    pending = [("", root_extent, root_size)]
    files = []
    while pending:
        prefix, extent, size = pending.pop()
        position = extent
        end = extent + size
        while position + 33 < end and position + 1 < len(blob):
            record_length = blob[position]
            if record_length == 0:
                position = (position + SECTOR) & ~(SECTOR - 1)
                continue
            flags = blob[position + 25]
            name_length = blob[position + 32]
            name = blob[position + 33: position + 33 + name_length].split(b";", 1)[0]
            extent_off = struct.unpack_from("<I", blob, position + 2)[0] * SECTOR
            length = struct.unpack_from("<I", blob, position + 10)[0]
            rr = rock_ridge_name(blob, position)
            label = rr if rr else name.decode("latin1", "replace")
            if name in (b"\x00", b"\x01"):
                position += record_length
                continue
            if flags & 0x02:
                pending.append((prefix + label + "/", extent_off, length))
            else:
                files.append((prefix + label, extent_off, length))
            position += record_length
    return files


def main(argv):
    if len(argv) != 3:
        print("usage: extract_boot_files.py <iso> <out-dir>", file=sys.stderr)
        return 2
    iso_path, out_dir = argv[1], argv[2]
    os.makedirs(out_dir, exist_ok=True)
    with open(iso_path, "rb") as iso:
        blob = iso.read()
    wanted = {
        "boot/asm-llm-os.elf": "asm-llm-os.elf",
        "boot/model.asmbin": "model.asmbin",
    }
    found = {}
    for name, offset, length in collect(blob):
        key = name.lstrip("/").lower()
        if key in wanted:
            found[key] = (offset, length)
    missing = [name for name in wanted if name not in found]
    if missing:
        print("error: ISO is missing " + ", ".join(missing), file=sys.stderr)
        print("saw:", file=sys.stderr)
        for name, offset, length in collect(blob):
            if "boot" in name.lower() or name.lower().endswith((".elf", ".asmbin")):
                print(f"  {name} @{offset} {length}", file=sys.stderr)
        return 1
    for key, filename in wanted.items():
        offset, length = found[key]
        destination = os.path.join(out_dir, filename)
        with open(destination, "wb") as out:
            out.write(blob[offset: offset + length])
        print(f"{filename}: {length} bytes at {offset}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
