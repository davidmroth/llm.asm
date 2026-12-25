"""Isolated MobileCode/Pi execution oracle client."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path
from typing import Any

from .models import OracleResult


DEFAULT_PI_IMAGE = "mobilecode-pi:local"
DEFAULT_HOST_ASM_EVAL = "/Users/davidroth/development/projects/asm/07-inference-api/eval"
DEFAULT_HOST_PI_SRC = "/Users/davidroth/development/projects/opencode-platform/pi"


class OracleError(RuntimeError):
    """Raised when the isolated Pi oracle container cannot execute."""


def _parse_oracle_payload(data: dict[str, Any]) -> OracleResult:
    return OracleResult(
        ok=bool(data.get("ok")),
        executed_action=str(data.get("executed_action", "none")),
        is_error=bool(data.get("is_error")),
        error_message=data.get("error_message"),
        final_content=data.get("final_content"),
        output_text=data.get("output_text"),
        details=data.get("details") or {},
    )


def first_existing_dir(candidates: list[Path]) -> Path | None:
    for candidate in candidates:
        if candidate.is_dir():
            return candidate
    return None


def is_pi_source_dir(path: Path) -> bool:
    return (path / "lib" / "strict-tool-arguments.mjs").is_file() and (path / "lib" / "edit-args.mjs").is_file()


def first_pi_source_dir(candidates: list[Path]) -> Path | None:
    for candidate in candidates:
        if is_pi_source_dir(candidate):
            return candidate
    return None


def host_eval_dir(eval_dir: Path) -> str:
    explicit = os.environ.get("ASM_EVAL_HOST_DIR", "").strip()
    if explicit:
        return explicit
    found = first_existing_dir([Path(DEFAULT_HOST_ASM_EVAL), eval_dir])
    return str((found or eval_dir).resolve())


def host_pi_dir(pi_src_dir: Path) -> str:
    explicit = os.environ.get("ASM_PI_SRC_HOST_DIR", "").strip()
    if explicit:
        return explicit
    found = first_pi_source_dir(
        [
            Path(DEFAULT_HOST_PI_SRC),
            Path.home() / ".local/llm-api/scorecard-src/pi",
            Path("/home/bot/mobilecode/pi"),
            pi_src_dir,
        ]
    )
    return str((found or pi_src_dir).resolve())


def _oracle_command(
    mode: str,
    eval_dir: Path,
    pi_src_dir: Path,
    pi_image: str,
) -> list[str]:
    if mode == "node":
        return ["node", str(eval_dir / "pi_oracle.mjs")]
    if mode == "auto" and shutil.which("node") and Path("/app/node_modules/@earendil-works/pi-coding-agent").is_dir():
        return ["node", str(eval_dir / "pi_oracle.mjs")]
    host_eval = host_eval_dir(eval_dir)
    host_pi = host_pi_dir(pi_src_dir)
    return [
        "docker",
        "run",
        "--rm",
        "-i",
        "--network",
        "none",
        "-e",
        "PI_LIB_DIR=/pi-src/lib",
        "-e",
        "PI_NODE_MODULES=/app/node_modules",
        "-v",
        f"{host_eval}:/eval:ro",
        "-v",
        f"{host_pi}:/pi-src:ro",
        "--entrypoint",
        "node",
        pi_image,
        "/eval/pi_oracle.mjs",
    ]


def run_oracle_batch(
    requests: list[dict[str, Any]],
    *,
    eval_dir: Path,
    pi_src_dir: Path | None = None,
    pi_image: str = DEFAULT_PI_IMAGE,
    mode: str = "auto",
    timeout_s: int = 60,
) -> list[OracleResult]:
    if not requests:
        return []
    resolved_pi = pi_src_dir or Path(DEFAULT_HOST_PI_SRC)
    cmd = _oracle_command(mode, eval_dir, resolved_pi, pi_image)
    payload = json.dumps({"batch": requests})
    env = dict(os.environ)
    if cmd[0] == "node":
        env.setdefault("PI_LIB_DIR", str(resolved_pi / "lib"))
        env.setdefault("PI_NODE_MODULES", "/app/node_modules")
    try:
        proc = subprocess.run(
            cmd,
            input=payload,
            capture_output=True,
            text=True,
            timeout=timeout_s,
            env=env,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise OracleError(f"isolated Pi oracle failed to launch: {exc}") from exc
    if proc.returncode != 0:
        raise OracleError(
            f"isolated Pi oracle exited {proc.returncode}: {proc.stderr.strip() or proc.stdout.strip()}"
        )
    try:
        parsed = json.loads(proc.stdout)
    except json.JSONDecodeError as exc:
        raise OracleError(f"invalid JSON from Pi oracle: {exc}: {proc.stdout[:300]!r}") from exc
    raw_results = parsed.get("results")
    if not isinstance(raw_results, list) or len(raw_results) != len(requests):
        raise OracleError("Pi oracle returned unexpected batch size")
    return [_parse_oracle_payload(item) for item in raw_results]


def run_oracle_single(
    request: dict[str, Any],
    **kwargs: Any,
) -> OracleResult:
    return run_oracle_batch([request], **kwargs)[0]
