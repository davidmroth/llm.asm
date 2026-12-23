"""Count token 196 on repeated 4,096-token prefill logs.

A correct read returns 248046. Token 196 is rejected even if a later
repeat is right. One-card and two-card scores stay separate.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

MATCH_TOKEN = 248046
MISS_TOKEN = 196
FIELDS = {"Cold token", "First token", "Cold parallel", "Warm parallel", "Chunk size"}


class TokenCountError(ValueError):
    """A log is missing the cold or warm token."""


def read_fields(text: str) -> dict[str, int]:
    fields = {}
    for line in text.splitlines():
        name, separator, value = line.partition(":")
        name = name.strip()
        if not separator or name not in FIELDS:
            continue
        if name in fields or not value.strip().isdecimal():
            raise TokenCountError(f"duplicate or invalid {name}")
        fields[name] = int(value)
    if not {"Cold token", "First token"} <= fields.keys():
        raise TokenCountError("log is missing Cold token or First token")
    return fields


def read_tokens(text: str) -> tuple[int, int, int | None]:
    fields = read_fields(text)
    return fields["Cold token"], fields["First token"], fields.get("Warm parallel")


def score_log(path: Path) -> dict[str, object]:
    fields = read_fields(path.read_text(errors="replace"))
    cold, warm = fields["Cold token"], fields["First token"]
    return {
        "path": str(path),
        "cold": cold,
        "warm": warm,
        "parallel": fields.get("Warm parallel"),
        "cold_parallel": fields.get("Cold parallel"),
        "chunk": fields.get("Chunk size"),
        "cold_ok": cold == MATCH_TOKEN,
        "warm_ok": warm == MATCH_TOKEN,
        "miss": cold == MISS_TOKEN or warm == MISS_TOKEN,
    }


def summarize(rows: list[dict[str, object]]) -> dict[str, int]:
    reads = len(rows)
    cold_miss = sum(1 for row in rows if not row["cold_ok"])
    warm_miss = sum(1 for row in rows if not row["warm_ok"])
    token_196 = sum(1 for row in rows if row["miss"])
    both_ok = sum(1 for row in rows if row["cold_ok"] and row["warm_ok"])
    return {
        "reads": reads,
        "both_ok": both_ok,
        "cold_miss": cold_miss,
        "warm_miss": warm_miss,
        "token_196": token_196,
    }


def format_summary(label: str, rows: list[dict[str, object]]) -> str:
    counts = summarize(rows)
    lines = [
        f"{label}: {counts['both_ok']}/{counts['reads']} reads returned {MATCH_TOKEN}",
        f"{label} token 196: {counts['token_196']}/{counts['reads']}",
        f"{label} cold miss: {counts['cold_miss']}",
        f"{label} warm miss: {counts['warm_miss']}",
    ]
    for row in rows:
        lines.append(
            f"{Path(str(row['path'])).name}: cold {row['cold']} warm {row['warm']}"
            + (f" parallel {row['parallel']}" if row["parallel"] is not None else "")
        )
    return "\n".join(lines)


def load_group(paths: list[Path]) -> list[dict[str, object]]:
    return [score_log(path) for path in paths]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--serial", nargs="*", default=[], type=Path)
    parser.add_argument("--split", nargs="*", default=[], type=Path)
    parser.add_argument("--gpu-only", nargs="*", default=[], type=Path)
    parser.add_argument("--require-chunk", type=int)
    args = parser.parse_args(argv)
    groups = (
        ("serial", load_group(args.serial)),
        ("split", load_group(args.split)),
        ("gpu-only", load_group(args.gpu_only)),
    )
    blocks = [format_summary(label, rows) for label, rows in groups if rows]
    if not blocks:
        print("no logs", file=sys.stderr)
        return 2
    print("\n\n".join(blocks))
    for label, rows in groups:
        for row in rows:
            if not row["cold_ok"] or not row["warm_ok"]:
                return 1
            if args.require_chunk is None:
                continue
            if row["chunk"] != args.require_chunk:
                print(f"{row['path']}: expected chunk {args.require_chunk}", file=sys.stderr)
                return 1
            expected = {"serial": 0, "split": 1}.get(label)
            if expected is not None and (row["cold_parallel"], row["parallel"]) != (expected, expected):
                print(f"{row['path']}: expected {label} on both passes", file=sys.stderr)
                return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
