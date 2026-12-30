"""Run one live-shaped serial Q4 decode and record storage plus token IDs."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import time
from pathlib import Path

from decode_io_probe import DecodeIoError, DecodeIoProbe, ProcessIo, read_process_io
from ram_prefetch_sweep import SweepError, SweepRun, env_for, parse_cli_log


FIRST_TOKEN = "First token:"


def _last_live_io(proc: subprocess.Popen[bytes], timeout_s: float) -> ProcessIo:
    deadline = time.time() + timeout_s
    last: ProcessIo | None = None
    while time.time() < deadline:
        try:
            last = read_process_io(proc.pid)
        except (FileNotFoundError, DecodeIoError, OSError):
            if last is not None:
                return last
            raise SweepError("CLI exited before a decode I/O snapshot")
        if proc.poll() is not None:
            if last is None:
                raise SweepError("CLI exited before a decode I/O snapshot")
            return last
        time.sleep(0.25)
    proc.kill()
    raise SweepError("decode I/O sampling timed out")


def wait_for_marker(log_path: Path, marker: str, proc: subprocess.Popen[bytes], timeout_s: float) -> None:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        if log_path.exists() and marker in log_path.read_text(encoding="utf-8", errors="replace"):
            return
        if proc.poll() is not None:
            raise SweepError(f"CLI exited before {marker!r}")
        time.sleep(0.2)
    raise SweepError(f"timed out waiting for {marker!r}")


def run_one(
    binary: Path,
    model: Path,
    ple: Path,
    token_file: Path,
    restore: Path | None,
    cached: int,
    generate: int,
    context: int,
    knobs: dict[str, int],
    label: str,
    log_path: Path,
    timeout_s: int,
) -> SweepRun:
    command = [
        str(binary),
        "-m", str(model),
        "--ple", str(ple),
        "--dual-gpu",
        "-c", str(context),
        "--token-file", str(token_file),
        "--force-tokens",
        "-n", str(generate),
    ]
    if restore is not None:
        command.extend(["--restore-checkpoint", str(restore), "--cached", str(cached)])
    env = os.environ.copy()
    env.update(env_for(knobs))
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("wb") as log:
        proc = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, env=env)
        probe = DecodeIoProbe(proc.pid)
        probe.begin_prefill()
        wait_for_marker(log_path, FIRST_TOKEN, proc, timeout_s)
        probe.end_prefill()
        probe.begin_decode()
        last_io = _last_live_io(proc, timeout_s)
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired as error:
            proc.kill()
            raise SweepError(f"{label} decode timed out") from error
        probe.end_decode_from(last_io)
    if proc.returncode != 0:
        raise SweepError(f"{label} CLI exited {proc.returncode}")
    parsed = parse_cli_log(log_path.read_text(encoding="utf-8", errors="replace"))
    decode = probe.decode
    if decode is None:
        raise SweepError(f"{label} decode I/O snapshot is missing")
    if decode.mem_available_bytes < (8 << 30):
        raise SweepError(f"{label} left less than 8 GiB RAM available")
    return SweepRun(
        label=label,
        decay=knobs["decay"],
        cap=knobs["cap"],
        lookahead=knobs["lookahead"],
        heat=knobs["heat"],
        first_token=int(parsed["first_token"]),
        decode_tok_s=float(parsed["decode_tok_s"]),
        tokens=int(parsed["tokens"]),
        generated_ids=tuple(parsed["generated_ids"]),
        drive_wait_ns=int(parsed["drive_wait_ns"]),
        decode_read_bytes=decode.read_bytes,
        decode_major_faults=decode.major_faults,
        decode_minor_faults=decode.minor_faults,
        mem_available_bytes=decode.mem_available_bytes,
        prefetch_issued=int(parsed["prefetch_issued"]),
        prefetch_hits=int(parsed["prefetch_hits"]),
        prefetch_wasted=int(parsed["prefetch_wasted"]),
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--ple", type=Path, required=True)
    parser.add_argument("--token-file", type=Path, required=True)
    parser.add_argument("--restore", type=Path)
    parser.add_argument("--cached", type=int, required=True)
    parser.add_argument("--generate", type=int, default=2048)
    parser.add_argument("--context", type=int, default=131072)
    parser.add_argument("--label", required=True)
    parser.add_argument("--decay", type=int, required=True)
    parser.add_argument("--cap", type=int, required=True)
    parser.add_argument("--lookahead", type=int, required=True)
    parser.add_argument("--heat", type=int, required=True)
    parser.add_argument("--log", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--timeout", type=int, default=900)
    options = parser.parse_args(argv)
    knobs = {
        "decay": options.decay,
        "cap": options.cap,
        "lookahead": options.lookahead,
        "heat": options.heat,
    }
    result = run_one(
        options.binary,
        options.model,
        options.ple,
        options.token_file,
        options.restore,
        options.cached,
        options.generate,
        options.context,
        knobs,
        options.label,
        options.log,
        options.timeout,
    )
    payload = result.__dict__.copy()
    payload["generated_ids"] = list(result.generated_ids)
    options.out.write_text(json.dumps(payload), encoding="utf-8")
    print(json.dumps({key: payload[key] for key in payload if key != "generated_ids"}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
