"""Target safety guards preventing production disruption or live workspace edits."""

from __future__ import annotations

import ipaddress
import subprocess
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from .models import Outcome, TargetCheckResult


def _is_loopback(host: str) -> bool:
    if host in ("localhost", "127.0.0.1", "::1"):
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def check_workspace_safe(workspace: Path) -> TargetCheckResult:
    resolved = str(workspace.resolve())
    forbidden_substrings = ("TotalWar Clone", "/opt/mobilecode", "/data/mobilecode")
    for token in forbidden_substrings:
        if token in resolved:
            return TargetCheckResult(
                allowed=False,
                outcome=Outcome.BLOCKED,
                reason=f"refusing to use live/production path as eval workspace: {resolved}",
                details={"workspace": resolved, "matched": token},
            )
    return TargetCheckResult(
        allowed=True,
        outcome=Outcome.PASSED,
        reason="disposable workspace path verified",
        details={"workspace": resolved},
    )


def check_endpoint_safe(
    target_url: str,
    conversation_id: str,
    safety: dict[str, Any],
    *,
    allow_idle_prod: bool = False,
    allow_mock: bool = False,
) -> TargetCheckResult:
    parsed = urlparse(target_url)
    host = (parsed.hostname or "").lower()
    port = parsed.port or (443 if parsed.scheme == "https" else 80)

    if parsed.scheme not in ("http", "https") or not host:
        return TargetCheckResult(
            allowed=False,
            outcome=Outcome.BLOCKED,
            reason=f"invalid target URL: {target_url}",
        )

    prefix = safety["trace_conversation_prefix"]
    if not conversation_id.startswith(prefix):
        return TargetCheckResult(
            allowed=False,
            outcome=Outcome.BLOCKED,
            reason=f"conversation_id must start with {prefix!r} for isolation (got {conversation_id!r})",
        )

    if host in {h.lower() for h in safety.get("forbidden_production_hosts", [])}:
        return TargetCheckResult(
            allowed=False,
            outcome=Outcome.BLOCKED,
            reason=f"target host {host} is a forbidden production UI/host endpoint",
        )

    prod_host = str(safety["production_inference_host"]).lower()
    prod_port = int(safety["production_inference_port"])
    if host == prod_host and port == prod_port and not allow_idle_prod:
        return TargetCheckResult(
            allowed=False,
            outcome=Outcome.BLOCKED,
            reason=(
                f"target {host}:{port} is the live production inference service; "
                "use an isolated endpoint/port or pass --allow-idle-prod during a maintenance window"
            ),
            details={"host": host, "port": port},
        )

    if _is_loopback(host) and not allow_mock:
        return TargetCheckResult(
            allowed=True,
            outcome=Outcome.PASSED,
            reason="isolated loopback endpoint verified",
            details={"host": host, "port": port, "loopback": True},
        )

    return TargetCheckResult(
        allowed=True,
        outcome=Outcome.PASSED,
        reason="target endpoint passed safety checks",
        details={"host": host, "port": port, "allow_idle_prod": allow_idle_prod},
    )


def parse_nvidia_smi_free_mib(output: str) -> list[dict[str, int]]:
    devices: list[dict[str, int]] = []
    for idx, raw_line in enumerate(output.splitlines()):
        line = raw_line.strip()
        if not line:
            continue
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 3:
            continue
        used = int(parts[1])
        total = int(parts[2])
        devices.append({"index": idx, "used_mib": used, "total_mib": total, "free_mib": total - used})
    return devices


def probe_gpu_headroom(
    host: str,
    ssh_user: str,
    ssh_key: str,
    min_free_mib: int,
    *,
    timeout_s: int = 10,
) -> TargetCheckResult:
    cmd = [
        "ssh",
        "-i",
        ssh_key,
        "-o",
        "IdentitiesOnly=yes",
        "-o",
        "BatchMode=yes",
        "-o",
        f"ConnectTimeout={timeout_s}",
        f"{ssh_user}@{host}",
        "nvidia-smi --query-gpu=index,memory.used,memory.total --format=csv,noheader,nounits",
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s + 5, check=False)
    except (OSError, subprocess.TimeoutExpired) as exc:
        return TargetCheckResult(
            allowed=False,
            outcome=Outcome.BLOCKED,
            reason=f"failed to probe GPU headroom on {ssh_user}@{host}: {exc}",
        )
    if proc.returncode != 0:
        return TargetCheckResult(
            allowed=False,
            outcome=Outcome.BLOCKED,
            reason=f"SSH GPU probe to {ssh_user}@{host} failed (exit {proc.returncode}): {proc.stderr.strip()}",
        )
    try:
        devices = parse_nvidia_smi_free_mib(proc.stdout)
    except ValueError as exc:
        return TargetCheckResult(
            allowed=False,
            outcome=Outcome.BLOCKED,
            reason=f"unexpected nvidia-smi output on {host}: {exc}",
        )
    if not devices:
        return TargetCheckResult(
            allowed=False,
            outcome=Outcome.BLOCKED,
            reason=f"no NVIDIA GPUs reported on {host}",
        )
    insufficient = [d for d in devices if d["free_mib"] < min_free_mib]
    if insufficient:
        summary = ", ".join(
            f"GPU {d['index']}: {d['used_mib']}/{d['total_mib']} MiB used ({d['free_mib']} MiB free)"
            for d in devices
        )
        return TargetCheckResult(
            allowed=False,
            outcome=Outcome.BLOCKED,
            reason=(
                f"isolated Flash Next worker needs >= {min_free_mib} MiB free per GPU on {host}, "
                f"but GPUs are occupied ({summary}); refusing to disrupt production"
            ),
            details={"host": host, "min_free_mib": min_free_mib, "devices": devices},
        )
    return TargetCheckResult(
        allowed=True,
        outcome=Outcome.PASSED,
        reason=f"GPU headroom verified on {host}",
        details={"host": host, "min_free_mib": min_free_mib, "devices": devices},
    )
