"""Start and stop the Flash Next service on the GPU host.

The greedy 2-way script copies this file to the host and calls one subcommand.
It reads process arguments from /proc and does not print the process environment
beyond the launcher keys listed below.
"""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

ENV_KEYS = (
    "CUDA_VISIBLE_DEVICES",
    "BIND_ADDR",
    "PORT",
    "FLASH_NEXT_VISION_BIN",
    "FLASH_NEXT_VISION_WEIGHTS",
    "VISION_CUDA_VISIBLE_DEVICES",
    "VISION_MAX_PIXELS",
    "PREFIX_DISCOVERY",
    "PREFIX_ANCHORS",
    "PREFIX_ANCHOR_DIR",
)


def parse_used_mib(text: str) -> list[int]:
    """Parse `nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits`."""
    values = [int(line.strip()) for line in text.splitlines() if line.strip()]
    if not values:
        raise ValueError("nvidia-smi returned no GPU memory samples")
    return values


def gpus_are_idle(used_mib: list[int], limit_mib: int) -> bool:
    """True when every GPU is under limit_mib. The new context starts only then."""
    return max(used_mib) < limit_mib


def flock_pid(locks_text: str, inode: int) -> int | None:
    """Return the pid holding an fcntl lock on inode, from /proc/locks text."""
    needle = str(inode)
    for line in locks_text.splitlines():
        parts = line.split()
        if len(parts) < 6 or parts[1] != "FLOCK":
            continue
        if parts[5].rsplit(":", 1)[-1] == needle:
            return int(parts[4])
    return None


def descendant_pids(root: int, ppid_map: dict[int, int]) -> list[int]:
    """Descendants of root, children before parents, so a stop can signal leaves first."""
    children: dict[int, list[int]] = {}
    for pid, parent in ppid_map.items():
        children.setdefault(parent, []).append(pid)
    ordered: list[int] = []

    def walk(pid: int) -> None:
        for child in children.get(pid, []):
            walk(child)
            ordered.append(child)

    walk(root)
    return ordered


def _cmdline(pid: int) -> list[str]:
    raw = Path(f"/proc/{pid}/cmdline").read_bytes()
    return [part.decode() for part in raw.split(b"\0") if part]


def _selected_env(pid: int) -> dict[str, str]:
    raw = Path(f"/proc/{pid}/environ").read_bytes()
    selected: dict[str, str] = {}
    for part in raw.split(b"\0"):
        if b"=" not in part:
            continue
        key, value = part.split(b"=", 1)
        name = key.decode()
        if name in ENV_KEYS:
            selected[name] = value.decode()
    return selected


def _ppid(pid: int) -> int | None:
    try:
        text = Path(f"/proc/{pid}/status").read_text()
    except OSError:
        return None
    for line in text.splitlines():
        if line.startswith("PPid:"):
            return int(line.split()[1])
    return None


def find_inference_servers() -> list[dict[str, object]]:
    """Live `inference-api ... --dual-gpu` processes."""
    found: list[dict[str, object]] = []
    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit():
            continue
        pid = int(entry.name)
        try:
            argv = _cmdline(pid)
            cwd = os.readlink(f"/proc/{pid}/cwd")
            env = _selected_env(pid)
        except OSError:
            continue
        if not argv or Path(argv[0]).name != "inference-api" or "--dual-gpu" not in argv:
            continue
        found.append({"pid": pid, "argv": argv, "cwd": cwd, "env": env})
    return found


def _ppid_map() -> dict[int, int]:
    mapping: dict[int, int] = {}
    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit():
            continue
        pid = int(entry.name)
        parent = _ppid(pid)
        if parent is not None:
            mapping[pid] = parent
    return mapping


def stop_process_tree(root: int) -> None:
    """SIGTERM the tree, then SIGKILL anything still present."""
    pids = descendant_pids(root, _ppid_map()) + [root]
    _signal(pids, signal.SIGTERM)
    deadline = time.monotonic() + 20
    while time.monotonic() < deadline and any(_alive(pid) for pid in pids):
        time.sleep(0.5)
    _signal([pid for pid in pids if _alive(pid)], signal.SIGKILL)


def is_worker_command(argv: list[str]) -> bool:
    """True when argv names the Flash Next worker binary."""
    return any(Path(part).name == "flash-next-worker" for part in argv)


def worker_pids(root: int) -> list[int]:
    """Worker descendants of the inference API, children before parents."""
    found: list[int] = []
    for pid in descendant_pids(root, _ppid_map()):
        try:
            argv = _cmdline(pid)
        except OSError:
            continue
        if is_worker_command(argv):
            found.append(pid)
    return found


def stop_workers(root: int) -> None:
    """Stop worker trees and leave the dashboard API running."""
    for pid in worker_pids(root):
        stop_process_tree(pid)


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


def _signal(pids: list[int], sig: int) -> None:
    for pid in pids:
        try:
            os.kill(pid, sig)
        except ProcessLookupError:
            continue


def wait_until_gpus_idle(limit_mib: int, attempts: int = 60) -> None:
    for _ in range(attempts):
        text = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            text=True,
        )
        if gpus_are_idle(parse_used_mib(text), limit_mib):
            return
        time.sleep(1)
    raise SystemExit(f"GPU memory stayed at or above {limit_mib} MiB")


def launch_spec(spec: dict[str, object]) -> None:
    """Replace this process with the inference server described by spec."""
    limit = spec.get("wait_for_gpu_below_mib")
    if limit is not None:
        wait_until_gpus_idle(int(limit))
    env = os.environ.copy()
    env.update(spec["env"])  # type: ignore[arg-type]
    os.chdir(str(spec["cwd"]))
    argv = list(spec["argv"])  # type: ignore[arg-type]
    os.execvpe(argv[0], argv, env)


def _command_capture() -> int:
    servers = find_inference_servers()
    if len(servers) != 1:
        names = [item["pid"] for item in servers]
        print(f"expected one inference-api, found {names}", file=sys.stderr)
        return 1
    json.dump(servers[0], sys.stdout)
    sys.stdout.write("\n")
    return 0


def _command_lock_pid(lock_path: str) -> int:
    inode = Path(lock_path).stat().st_ino
    pid = flock_pid(Path("/proc/locks").read_text(), inode)
    if pid is None:
        return 1
    print(pid)
    return 0


def _command_cmdline(pid_text: str) -> int:
    json.dump(_cmdline(int(pid_text)), sys.stdout)
    sys.stdout.write("\n")
    return 0


def main(argv: list[str]) -> int:
    if len(argv) < 2:
        print(
            "usage: host_ctl.py capture | lock-pid PATH | cmdline PID | stop PID | stop-workers PID | launch SPEC",
            file=sys.stderr,
        )
        return 64
    command = argv[1]
    if command == "capture":
        return _command_capture()
    if command == "lock-pid" and len(argv) == 3:
        return _command_lock_pid(argv[2])
    if command == "cmdline" and len(argv) == 3:
        return _command_cmdline(argv[2])
    if command == "stop" and len(argv) == 3:
        stop_process_tree(int(argv[2]))
        return 0
    if command == "stop-workers" and len(argv) == 3:
        stop_workers(int(argv[2]))
        return 0
    if command == "launch" and len(argv) == 3:
        launch_spec(json.loads(Path(argv[2]).read_text()))
        return 0
    print(
        "usage: host_ctl.py capture | lock-pid PATH | cmdline PID | stop PID | stop-workers PID | launch SPEC",
        file=sys.stderr,
    )
    return 64


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
