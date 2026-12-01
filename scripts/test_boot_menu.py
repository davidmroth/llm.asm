#!/usr/bin/env python3
"""Lock the GRUB menu contract for the ultrawide GOP handoff.

The photographed failure is GRUB's own text:

    WARNING: no console will be available to OS
    error: no suitable video mode found.

The first line is printed only for a kernel that did not request a linear
framebuffer. The menu that replaces it must adopt the firmware mode before
the multiboot command, then set gfxpayload=keep after that command, because
GRUB rewrites gfxpayload while loading the kernel.
"""

import pathlib
import sys

MENU_MARKERS = (
    'echo "asm-llm: keeping the firmware display"',
    "insmod efi_gop",
    "set gfxmode=auto",
    "terminal_output gfxterm serial",
    'echo "asm-llm: loading the kernel"',
    "multiboot /boot/asm-llm-os.elf",
    "set gfxpayload=keep",
    'echo "asm-llm: loading the model"',
    "module /boot/model.asmbin",
    'echo "asm-llm: starting"',
    "boot",
)


def menu_body(script_text):
    start = script_text.find('menuentry "asm-llm OS v2.0')
    if start < 0:
        raise AssertionError("mkiso.sh has no asm-llm menuentry")
    end = script_text.find("\nEOF", start)
    if end < 0:
        raise AssertionError("mkiso.sh menuentry is not closed by EOF")
    return script_text[start:end]


def command_lines(body):
    lines = []
    for raw in body.splitlines():
        line = raw.strip()
        if line and not line.startswith("#"):
            lines.append(line)
    return lines


def line_matches(line, marker):
    if marker == "boot":
        return line == "boot"
    if marker.startswith("multiboot "):
        return line == marker or line.startswith(marker + " ")
    return line == marker


def assert_menu_order(body):
    if "3440x1440" in body:
        raise AssertionError("menu still requests a fixed ultrawide mode")
    lines = command_lines(body)
    positions = []
    for marker in MENU_MARKERS:
        matches = [index for index, line in enumerate(lines) if line_matches(line, marker)]
        if not matches:
            raise AssertionError(f"menu is missing {marker!r}")
        positions.append(matches[0])
    if positions != sorted(positions):
        ordered = [MENU_MARKERS[index] for index in sorted(range(len(positions)), key=lambda item: positions[item])]
        raise AssertionError("menu steps are out of order: " + ", ".join(ordered))
    keep_at = positions[MENU_MARKERS.index("set gfxpayload=keep")]
    multiboot_at = positions[MENU_MARKERS.index("multiboot /boot/asm-llm-os.elf")]
    if keep_at < multiboot_at:
        raise AssertionError("gfxpayload=keep is overwritten by the multiboot command")


def assert_iso(iso_path):
    blob = pathlib.Path(iso_path).read_bytes()
    text = blob.decode("latin1")
    body_at = text.find('menuentry "asm-llm OS v2.0')
    if body_at < 0:
        raise AssertionError(f"{iso_path} has no asm-llm menuentry")
    body = text[body_at:body_at + 1200]
    assert_menu_order(body)
    print(f"iso menu ok: {iso_path} ({len(blob)} bytes)")


def main(argv):
    script = pathlib.Path(__file__).resolve().parent / "mkiso.sh"
    assert_menu_order(menu_body(script.read_text()))
    print(f"menu source ok: {script}")
    if len(argv) > 2:
        print("usage: test_boot_menu.py [image.iso]", file=sys.stderr)
        return 2
    if len(argv) == 2:
        assert_iso(argv[1])
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
