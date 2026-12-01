#!/usr/bin/env python3
"""Boot the bare-metal kernel in QEMU and type on an emulated keyboard.

Each topology has exactly one keyboard. The USB topologies run with no PS/2
controller (i8042=off), so a key that reaches the prompt can only have come
through the xHCI driver; the PS/2 topology has no USB controller at all. Keys
are injected with the QMP `send-key` command; serial input is never written.

The same boot also checks the live power line: it is read straight out of
VGA text memory, must sit on the bottom row, and must stay there when the
text above it scrolls.

Each check has one pass/fail criterion and prints `ok` or `FAIL` with the
evidence. The process exit code is the number of failed checks.
"""
import argparse
import dataclasses
import json
import os
import select
import socket
import struct
import subprocess
import sys
import tempfile
import time
import zlib

PROMPT = b"asm-llm> "

VGA_TEXT_BASE = 0xB8000
VGA_COLS = 80
VGA_STATUS_ROW = 24
VGA_STATUS_ATTR = 0x1F
STATUS_TIMEOUT = 6


def idle_power_line(smp):
    """The status row of an idle guest.

    QEMU's software CPU reads every power MSR as zero and has no MWAIT here,
    so each figure is either zero or reported as unavailable. That makes the
    whole row predictable, which is what lets it be compared exactly.
    """
    line = (f"pwr -- W  cpu0 busy 0% -- MHz c6 0%  aps asleep 0/{smp - 1}"
            "  pkg c2+ 0%  -- C")
    return line.ljust(VGA_COLS)

@dataclasses.dataclass(frozen=True)
class Topology:
    """Where the one keyboard is plugged in, and what the boot log must say."""
    devices: tuple
    keyboard: str = "usb"        # driver named on the `asm-llm: keyboard` line
    i8042: str = "off"           # QEMU's i8042 always carries a PS/2 keyboard
    usb_keyboards: int = 1       # xHCI controllers that must report a keyboard


TOPOLOGIES = {
    # Keyboard directly on a root port.
    "root": Topology(("-device", "qemu-xhci,id=xhci",
                      "-device", "usb-kbd,bus=xhci.0,port=1")),
    # Keyboard behind a full-speed hub, the way most desks are wired.
    "hub": Topology(("-device", "qemu-xhci,id=xhci",
                     "-device", "usb-hub,bus=xhci.0,port=1",
                     "-device", "usb-kbd,bus=xhci.0,port=1.2")),
    # A mouse on an earlier port must not hide the keyboard on a later one.
    "mouse-first": Topology(("-device", "qemu-xhci,id=xhci",
                             "-device", "usb-mouse,bus=xhci.0,port=1",
                             "-device", "usb-kbd,bus=xhci.0,port=2")),
    # Two controllers; the keyboard is on the second one in PCI order.
    "second-controller": Topology(("-device", "qemu-xhci,id=empty,addr=0x05",
                                   "-device", "qemu-xhci,id=xhci,addr=0x06",
                                   "-device", "usb-kbd,bus=xhci.0,port=1")),
    # A laptop's built-in keyboard: PS/2 behind the 8042, no USB at all.
    "ps2": Topology((), keyboard="ps/2", i8042="on", usb_keyboards=0),
}


class Machine:
    """One QEMU guest with a serial pipe and a QMP control socket."""

    def __init__(self, kernel, model, topology, smp, ram, extra):
        self.dir = tempfile.mkdtemp(prefix="asm-qemu-")
        self.qmp_path = os.path.join(self.dir, "qmp.sock")
        cmd = [
            "qemu-system-x86_64",
            "-machine", f"q35,i8042={topology.i8042}",
            # QEMU's software CPU advertises MWAIT interrupt-break and then
            # faults on it, so MONITOR is hidden and the kernel idles in hlt.
            "-cpu", "max,-monitor",
            "-smp", str(smp),
            "-m", ram,
            "-kernel", kernel,
            "-initrd", model,
            "-display", "none",
            "-serial", "stdio",
            "-monitor", "none",
            "-qmp", f"unix:{self.qmp_path},server=on,wait=off",
            "-no-reboot",
        ] + list(topology.devices) + extra
        self.proc = subprocess.Popen(cmd, stdin=subprocess.DEVNULL,
                                     stdout=subprocess.PIPE,
                                     stderr=subprocess.STDOUT)
        os.set_blocking(self.proc.stdout.fileno(), False)
        self.serial = b""
        self.qmp = None

    def pump(self, seconds):
        """Collect serial output for up to `seconds`."""
        fd = self.proc.stdout.fileno()
        ready, _, _ = select.select([fd], [], [], seconds)
        if ready:
            try:
                chunk = os.read(fd, 65536)
            except BlockingIOError:
                chunk = b""
            self.serial += chunk

    def wait_for(self, needle, timeout, start=0):
        """Return the offset just past `needle`, or -1 on timeout or exit."""
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            at = self.serial.find(needle, start)
            if at >= 0:
                return at + len(needle)
            if self.proc.poll() is not None:
                self.pump(0.2)
                at = self.serial.find(needle, start)
                return at + len(needle) if at >= 0 else -1
            self.pump(0.25)
        return -1

    def echo_after(self, start, expected, timeout):
        """Serial bytes after `start`, cut to len(expected), once they arrive."""
        deadline = time.monotonic() + timeout
        while (len(self.serial) - start < len(expected)
               and time.monotonic() < deadline and self.proc.poll() is None):
            self.pump(0.1)
        return self.serial[start:start + len(expected)]

    def qmp_connect(self):
        deadline = time.monotonic() + 15
        while True:
            try:
                sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
                sock.connect(self.qmp_path)
                break
            except OSError:
                if time.monotonic() > deadline:
                    raise
                time.sleep(0.2)
        self.qmp = sock.makefile("rwb", buffering=0)
        self.qmp.readline()
        self.qmp_command("qmp_capabilities")

    def qmp_command(self, name, **arguments):
        request = {"execute": name}
        if arguments:
            request["arguments"] = arguments
        self.qmp.write(json.dumps(request).encode() + b"\n")
        while True:
            reply = json.loads(self.qmp.readline())
            if "return" in reply or "error" in reply:
                return reply

    def press(self, *qcodes):
        keys = [{"type": "qcode", "data": code} for code in qcodes]
        reply = self.qmp_command("send-key", keys=keys, **{"hold-time": 60})
        if "error" in reply:
            raise RuntimeError(f"send-key {qcodes}: {reply['error']}")
        # Release must land in its own HID report before the next key.
        self.idle(0.35)

    def idle(self, seconds):
        """Let the guest run while its serial output keeps being collected."""
        deadline = time.monotonic() + seconds
        while time.monotonic() < deadline:
            self.pump(0.05)

    def text_row(self, row):
        """One row of the VGA text screen as (characters, attribute bytes)."""
        dump = os.path.join(self.dir, "row.bin")
        reply = self.qmp_command("pmemsave", val=VGA_TEXT_BASE + row * VGA_COLS * 2,
                                 size=VGA_COLS * 2, filename=dump)
        if "error" in reply:
            raise RuntimeError(f"pmemsave: {reply['error']}")
        with open(dump, "rb") as handle:
            cells = handle.read()
        return cells[0::2].decode("latin-1"), cells[1::2]

    def row_settles_to(self, row, expected, timeout):
        """Poll a screen row until it reads `expected`; return its last text."""
        deadline = time.monotonic() + timeout
        while True:
            text, _ = self.text_row(row)
            if text == expected or time.monotonic() > deadline:
                return text
            self.idle(0.25)

    def screenshot(self, png_path):
        ppm = os.path.join(self.dir, "screen.ppm")
        reply = self.qmp_command("screendump", filename=ppm)
        if "error" in reply:
            raise RuntimeError(f"screendump: {reply['error']}")
        time.sleep(0.5)
        write_png(ppm, png_path)

    def stop(self):
        if self.proc.poll() is None:
            self.proc.kill()
        self.proc.wait()


def write_png(ppm_path, png_path):
    """Convert QEMU's binary PPM screendump to PNG."""
    with open(ppm_path, "rb") as handle:
        data = handle.read()
    fields = data.split(None, 4)
    if fields[0] != b"P6":
        raise ValueError("screendump is not a binary PPM")
    width, height = int(fields[1]), int(fields[2])
    pixels = fields[4][-width * height * 3:]
    rows = b"".join(b"\x00" + pixels[y * width * 3:(y + 1) * width * 3]
                    for y in range(height))

    def chunk(kind, body):
        crc = zlib.crc32(kind + body) & 0xFFFFFFFF
        return struct.pack(">I", len(body)) + kind + body + struct.pack(">I", crc)

    header = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    with open(png_path, "wb") as handle:
        handle.write(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header)
                     + chunk(b"IDAT", zlib.compress(rows, 6))
                     + chunk(b"IEND", b""))


class Report:
    def __init__(self):
        self.failed = 0

    def check(self, name, passed, evidence):
        print(f"{'ok  ' if passed else 'FAIL'} {name}: {evidence}", flush=True)
        if not passed:
            self.failed += 1
        return passed


def boot_lines(serial, prefix):
    text = serial.decode("utf-8", errors="replace")
    return [line for line in text.splitlines() if line.startswith(prefix)]


def check_status_row(name, machine, args, report):
    """The bottom screen row is the live power line and never scrolls away."""
    expected = idle_power_line(args.smp)
    shown = machine.row_settles_to(VGA_STATUS_ROW, expected, STATUS_TIMEOUT)
    report.check(f"{name}: bottom row shows the power line within "
                 f"{STATUS_TIMEOUT}s", shown == expected, repr(shown.rstrip()))

    top_before, _ = machine.text_row(0)
    for _ in range(3):
        for code in ("slash", "h", "e", "l", "p", "ret"):
            machine.press(code)
    top_after, _ = machine.text_row(0)
    report.check(f"{name}: three /help commands scroll the screen",
                 top_after != top_before, repr(top_after.rstrip()))

    shown = machine.row_settles_to(VGA_STATUS_ROW, expected, STATUS_TIMEOUT)
    _, colours = machine.text_row(VGA_STATUS_ROW)
    report.check(f"{name}: power line is still on the bottom row after the scroll",
                 shown == expected, repr(shown.rstrip()))
    report.check(f"{name}: no scrolled text landed on the status row",
                 set(colours) == {VGA_STATUS_ATTR}, sorted(set(colours)))


def run_topology(name, args, report):
    print(f"--- topology: {name}", flush=True)
    topology = TOPOLOGIES[name]
    machine = Machine(args.kernel, args.model, topology, args.smp,
                      args.ram, args.qemu_arg)
    try:
        machine.qmp_connect()
        prompt_at = machine.wait_for(PROMPT, args.boot_timeout)
        if not report.check(f"{name}: prompt appears within {args.boot_timeout}s",
                            prompt_at >= 0,
                            "prompt reached" if prompt_at >= 0 else
                            machine.serial[-600:].decode("utf-8", "replace")):
            return

        kbd = boot_lines(machine.serial, "asm-llm: keyboard")
        report.check(f"{name}: keyboard line names {topology.keyboard}",
                     kbd == [f"asm-llm: keyboard {topology.keyboard}"], kbd)

        xhci = boot_lines(machine.serial, "asm-llm: xhci")
        attached = [line for line in xhci if line.endswith(" kbds 1 key")]
        report.check(f"{name}: {topology.usb_keyboards} xHCI controller(s) "
                     "report one keyboard",
                     len(attached) == topology.usb_keyboards, xhci)

        # The echo after the prompt must be exactly what was typed, byte for byte.
        machine.press("shift", "a")
        echo = machine.echo_after(prompt_at, b"A", args.key_timeout)
        report.check(f"{name}: Shift+a echoes exactly 'A'", echo == b"A", echo)

        machine.press("backspace")
        erased = b"A\x08 \x08"
        echo = machine.echo_after(prompt_at, erased, args.key_timeout)
        report.check(f"{name}: Backspace erases the character",
                     echo == erased, echo)

        for code in ("slash", "t", "h", "i", "n", "k"):
            machine.press(code)
        typed = erased + b"/think"
        echo = machine.echo_after(prompt_at, typed, args.key_timeout)
        report.check(f"{name}: '/think' is echoed once, in order",
                     echo == typed, echo)

        machine.press("ret")
        ran = machine.wait_for(b"[mode] think=1", args.key_timeout, prompt_at)
        report.check(f"{name}: Enter runs the /think command",
                     ran >= 0, machine.serial[prompt_at:prompt_at + 120])

        check_status_row(name, machine, args, report)

        if args.screenshot:
            shot = f"{args.screenshot}-{name}.png"
            machine.screenshot(shot)
            print(f"screenshot {shot}", flush=True)

        for code in ("slash", "h", "a", "l", "t", "ret"):
            machine.press(code)
        halted = machine.wait_for(b"Powering off", args.key_timeout, prompt_at)
        report.check(f"{name}: /halt typed on the keyboard powers the machine off",
                     halted >= 0, machine.serial[-160:])
    finally:
        machine.stop()
        if args.verbose:
            sys.stdout.write(machine.serial.decode("utf-8", "replace"))
            sys.stdout.write("\n")
            sys.stdout.flush()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kernel", default="build/asm-llm-os.elf")
    parser.add_argument("--model", default="models/qwen3-0.6b-q8_0.asmbin")
    parser.add_argument("--topology", action="append", choices=sorted(TOPOLOGIES))
    parser.add_argument("--smp", type=int, default=2)
    parser.add_argument("--ram", default="6G")
    parser.add_argument("--boot-timeout", type=int, default=240)
    parser.add_argument("--key-timeout", type=int, default=20)
    parser.add_argument("--screenshot", help="PNG path prefix for a screendump")
    parser.add_argument("--qemu-arg", action="append", default=[])
    parser.add_argument("--verbose", action="store_true",
                        help="print the full serial log of each guest")
    args = parser.parse_args()

    report = Report()
    for name in args.topology or sorted(TOPOLOGIES):
        run_topology(name, args, report)
    print(f"{'PASS' if report.failed == 0 else 'FAILED'}: "
          f"{report.failed} failed check(s)", flush=True)
    return report.failed


if __name__ == "__main__":
    sys.exit(main())
