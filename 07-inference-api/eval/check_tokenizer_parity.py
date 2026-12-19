#!/usr/bin/env python3
"""Compare HF Qwen3.8-Flash-Next tokenization against ASM raw-byte BPE and pre-tokenized framing.

Usage:
    python3 check_tokenizer_parity.py --tokenizer /path/to/tokenizer.json --fixtures-dir eval/fixtures
    python3 check_tokenizer_parity.py --tokenizer /path/to/tokenizer.json --fixtures-dir eval/fixtures --mode baseline
    python3 check_tokenizer_parity.py --tokenizer /path/to/tokenizer.json --frames-json /path/to/rust_frames.json
"""

from __future__ import annotations

import argparse
import base64
import json
import os
from pathlib import Path
import sys
from typing import Any


def build_byte_bpe_tables(raw: dict[str, Any]) -> tuple[list[int], dict[tuple[int, int], tuple[int, int]], list[bytes]]:
    vocab = raw["model"]["vocab"]
    merges = raw["model"]["merges"]

    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    extra = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + extra)
            extra += 1
    enc_byte = {b: chr(c) for b, c in zip(bs, cs)}
    dec_char = {chr(c): b for b, c in zip(bs, cs)}

    b2t = [vocab[enc_byte[b]] for b in range(256)]
    merge_table: dict[tuple[int, int], tuple[int, int]] = {}
    for rank, merge in enumerate(merges):
        left, right = merge.split(" ") if isinstance(merge, str) else merge
        merge_table[(vocab[left], vocab[right])] = (rank, vocab[left + right])

    max_id = max(vocab.values())
    id_bytes: list[bytes] = [b""] * (max_id + 1)
    for token_str, token_id in vocab.items():
        if all(ch in dec_char for ch in token_str):
            id_bytes[token_id] = bytes(dec_char[ch] for ch in token_str)
        else:
            id_bytes[token_id] = token_str.encode("utf-8", errors="replace")

    return b2t, merge_table, id_bytes


def asm_bpe_encode(text: str, b2t: list[int], merge_table: dict[tuple[int, int], tuple[int, int]]) -> list[int]:
    ids = [b2t[b] for b in text.encode("utf-8")]
    while len(ids) >= 2:
        best: tuple[int, int] | None = None
        best_i = -1
        for i in range(len(ids) - 1):
            entry = merge_table.get((ids[i], ids[i + 1]))
            if entry is not None and (best is None or entry[0] < best[0]):
                best = entry
                best_i = i
        if best is None:
            break
        ids[best_i] = best[1]
        del ids[best_i + 1]
    return ids


def first_divergence(
    expected_ids: list[int],
    actual_ids: list[int],
    id_bytes: list[bytes],
) -> dict[str, Any] | None:
    shared = min(len(expected_ids), len(actual_ids))
    for idx in range(shared):
        if expected_ids[idx] != actual_ids[idx]:
            exp_id = expected_ids[idx]
            act_id = actual_ids[idx]
            exp_b = id_bytes[exp_id] if exp_id < len(id_bytes) else b""
            act_b = id_bytes[act_id] if act_id < len(id_bytes) else b""
            return {
                "index": idx,
                "expected_id": exp_id,
                "actual_id": act_id,
                "expected_repr": repr(exp_b.decode("utf-8", errors="replace")),
                "actual_repr": repr(act_b.decode("utf-8", errors="replace")),
                "expected_bytes_b64": base64.b64encode(exp_b).decode(),
                "actual_bytes_b64": base64.b64encode(act_b).decode(),
            }
    if len(expected_ids) != len(actual_ids):
        return {
            "index": shared,
            "expected_id": expected_ids[shared] if shared < len(expected_ids) else None,
            "actual_id": actual_ids[shared] if shared < len(actual_ids) else None,
            "length_expected": len(expected_ids),
            "length_actual": len(actual_ids),
        }
    return None


def main() -> int:
    parser = argparse.ArgumentParser(description="Check HF vs ASM BPE tokenizer parity.")
    parser.add_argument(
        "--tokenizer",
        default=os.path.join(os.environ.get("FLASH_NEXT_TOKENIZER_DIR", ""), "tokenizer.json"),
        help="Path to Qwen3.8-Flash-Next tokenizer.json",
    )
    parser.add_argument(
        "--fixtures-dir",
        default=str(Path(__file__).resolve().parent / "fixtures"),
        help="Directory with incidents.json, variants.json, heldout.json",
    )
    parser.add_argument(
        "--mode",
        choices=("both", "baseline", "pretokenized"),
        default="both",
    )
    parser.add_argument(
        "--frames-json",
        default=None,
        help="Optional JSON list of {label, text, frames} produced by Rust pretokenize::split.",
    )
    args = parser.parse_args()

    from tokenizers import Tokenizer
    import regex

    tok_path = Path(args.tokenizer)
    tok = Tokenizer.from_file(str(tok_path))
    if not hasattr(tok, "encode"):
        raise SystemExit("installed tokenizers package lacks Tokenizer.encode(); install 'tokenizers<1'")
    raw = json.loads(tok_path.read_text(encoding="utf-8"))
    b2t, merge_table, id_bytes = build_byte_bpe_tables(raw)
    pattern = regex.compile(raw["pre_tokenizer"]["pretokenizers"][0]["pattern"]["Regex"])

    report: dict[str, Any] = {"tokenizer": str(tok_path)}

    if args.frames_json:
        cases = json.loads(Path(args.frames_json).read_text(encoding="utf-8"))
        mismatches = []
        for case in cases:
            expected = tok.encode(case["text"], add_special_tokens=False).ids
            actual: list[int] = []
            for piece in case["frames"]:
                actual.extend(asm_bpe_encode(piece, b2t, merge_table))
            div = first_divergence(expected, actual, id_bytes)
            if div is not None:
                mismatches.append({"label": case["label"], "divergence": div})
        report["rust_frames"] = {
            "total": len(cases),
            "exact_matches": len(cases) - len(mismatches),
            "mismatches": len(mismatches),
            "first_divergences": mismatches[:10],
        }
        print(json.dumps(report, indent=2))
        return 0 if not mismatches else 1

    fixtures_dir = Path(args.fixtures_dir)
    entries: list[tuple[str, str, str]] = []
    for cohort in ("incidents", "variants", "heldout"):
        data = json.loads((fixtures_dir / f"{cohort}.json").read_text(encoding="utf-8"))
        for task in data["tasks"]:
            for field in ("input_content", "expected_content", "prompt"):
                entries.append((task["id"], field, task[field]))

    exit_code = 0
    for mode in (("baseline", "pretokenized") if args.mode == "both" else (args.mode,)):
        mismatches = []
        for task_id, field, text in entries:
            expected = tok.encode(text, add_special_tokens=False).ids
            if mode == "baseline":
                actual = asm_bpe_encode(text, b2t, merge_table)
            else:
                actual = []
                for match in pattern.finditer(text):
                    actual.extend(asm_bpe_encode(match.group(0), b2t, merge_table))
            div = first_divergence(expected, actual, id_bytes)
            if div is not None:
                mismatches.append({"task_id": task_id, "field": field, "divergence": div})
        report[mode] = {
            "total": len(entries),
            "exact_matches": len(entries) - len(mismatches),
            "mismatches": len(mismatches),
            "sample_divergences": mismatches[:10],
        }
        if mode == "pretokenized" and mismatches:
            exit_code = 1

    print(json.dumps(report, indent=2))
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
