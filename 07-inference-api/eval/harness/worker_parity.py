"""Worker framing, discovery, forced-decode, and tokenizer parity checks."""

from __future__ import annotations

import base64
import struct
from typing import Any

from .models import Divergence, Outcome


def encode_frame_stream(segments: list[tuple[str, Any]]) -> bytes:
    """Encode a Q4W4/Q4D3 framed prompt stream: ('token', id) or ('text', str)."""
    out = bytearray()
    for kind, value in segments:
        if kind == "token":
            token_id = int(value)
            if token_id < 0 or token_id >= (1 << 31):
                raise ValueError(f"control token id out of range: {token_id}")
            out.extend(struct.pack("<I", token_id | 0x80000000))
        elif kind == "text":
            data = str(value).encode("utf-8")
            if data:
                out.extend(struct.pack("<I", len(data)))
                out.extend(data)
        else:
            raise ValueError(f"unknown segment kind: {kind}")
    out.extend(struct.pack("<I", 0))
    return bytes(out)


def decode_frame_stream(data: bytes) -> list[tuple[str, Any]]:
    """Decode a Q4W4/Q4D3 framed prompt stream back into segments."""
    segments: list[tuple[str, Any]] = []
    pos = 0
    while pos + 4 <= len(data):
        word = struct.unpack_from("<I", data, pos)[0]
        pos += 4
        if word == 0:
            if pos != len(data):
                raise ValueError(f"trailing {len(data) - pos} bytes after terminator")
            return segments
        if word & 0x80000000:
            segments.append(("token", word & 0x7FFFFFFF))
        else:
            end = pos + word
            if end > len(data):
                raise ValueError(f"truncated text frame: need {word} bytes, have {len(data) - pos}")
            segments.append(("text", data[pos:end].decode("utf-8")))
            pos = end
    raise ValueError("missing 0x00000000 stream terminator")


def encode_limit_word(
    limit: int,
    *,
    cache: bool = True,
    vision: bool = False,
    preserve_prefix: bool = False,
    trace_tokens: bool = False,
) -> int:
    if not (0 <= limit < (1 << 28)):
        raise ValueError(f"limit exceeds 28-bit payload: {limit}")
    return (
        limit
        | ((0 if (cache and not vision) else 1) << 31)
        | ((1 if vision else 0) << 30)
        | ((1 if preserve_prefix else 0) << 29)
        | ((1 if trace_tokens else 0) << 28)
    )


def find_first_token_divergence(
    expected_ids: list[int],
    actual_ids: list[int],
    *,
    layer: str = "worker_tokenize",
    decoder_fn: Any = None,
) -> Divergence | None:
    shared = min(len(expected_ids), len(actual_ids))
    for idx in range(shared):
        if expected_ids[idx] != actual_ids[idx]:
            exp_bytes = decoder_fn(expected_ids[idx]) if decoder_fn else None
            act_bytes = decoder_fn(actual_ids[idx]) if decoder_fn else None
            return Divergence(
                layer=layer,
                index=idx,
                expected_id=expected_ids[idx],
                actual_id=actual_ids[idx],
                expected_bytes_b64=base64.b64encode(exp_bytes).decode() if exp_bytes is not None else None,
                actual_bytes_b64=base64.b64encode(act_bytes).decode() if act_bytes is not None else None,
                context=f"token mismatch at index {idx}: expected {expected_ids[idx]}, got {actual_ids[idx]}",
            )
    if len(expected_ids) != len(actual_ids):
        return Divergence(
            layer=layer,
            index=shared,
            expected_id=expected_ids[shared] if shared < len(expected_ids) else None,
            actual_id=actual_ids[shared] if shared < len(actual_ids) else None,
            expected_bytes_b64=None,
            actual_bytes_b64=None,
            context=f"length mismatch: expected {len(expected_ids)} tokens, got {len(actual_ids)}",
        )
    return None


def find_first_byte_divergence(
    expected: bytes,
    actual: bytes,
    *,
    layer: str = "worker_detokenize",
) -> Divergence | None:
    shared = min(len(expected), len(actual))
    for idx in range(shared):
        if expected[idx] != actual[idx]:
            start = max(0, idx - 8)
            end = min(shared, idx + 8)
            return Divergence(
                layer=layer,
                index=idx,
                expected_id=None,
                actual_id=None,
                expected_bytes_b64=base64.b64encode(expected[start:end]).decode(),
                actual_bytes_b64=base64.b64encode(actual[start:end]).decode(),
                context=f"byte mismatch at offset {idx}: expected 0x{expected[idx]:02x}, got 0x{actual[idx]:02x}",
            )
    if len(expected) != len(actual):
        return Divergence(
            layer=layer,
            index=shared,
            expected_id=None,
            actual_id=None,
            expected_bytes_b64=None,
            actual_bytes_b64=None,
            context=f"byte length mismatch: expected {len(expected)}, got {len(actual)}",
        )
    return None


def run_mock_worker_protocol_checks() -> dict[str, Any]:
    """Verify Q4W4/Q4D3 framing, limit flag bits, and divergence detectors without a GPU."""
    checks = []
    sample = [
        ("token", 248045),
        ("text", "user\n    this.hash.query();\n"),
        ("token", 248046),
        ("text", "\t  return \"flee → rear\";\r\n"),
    ]
    encoded = encode_frame_stream(sample)
    decoded = decode_frame_stream(encoded)
    checks.append({"name": "frame_roundtrip_whitespace_unicode", "passed": decoded == sample})

    flags_ok = (
        encode_limit_word(64) == 64
        and encode_limit_word(64, cache=False) == (64 | (1 << 31))
        and encode_limit_word(64, vision=True) == (64 | (1 << 31) | (1 << 30))
        and encode_limit_word(64, preserve_prefix=True) == (64 | (1 << 29))
        and encode_limit_word(64, trace_tokens=True) == (64 | (1 << 28))
        and encode_limit_word(64, preserve_prefix=True, trace_tokens=True) == (64 | (1 << 29) | (1 << 28))
    )
    checks.append({"name": "limit_word_bits_28_to_31", "passed": flags_ok})

    tok_div = find_first_token_divergence([10, 20, 30], [10, 21, 30])
    checks.append({"name": "detects_first_token_divergence", "passed": tok_div is not None and tok_div.index == 1})

    byte_div = find_first_byte_divergence(b"  step()", b"   step()")
    checks.append({"name": "detects_extra_leading_space_byte", "passed": byte_div is not None and byte_div.index == 2})

    no_div = find_first_token_divergence([10, 20, 30], [10, 20, 30])
    checks.append({"name": "clean_match_reports_none", "passed": no_div is None})

    passed = all(c["passed"] for c in checks)
    return {
        "outcome": Outcome.PASSED.value if passed else Outcome.FAILED.value,
        "passed": passed,
        "checks_total": len(checks),
        "checks_passed": sum(1 for c in checks if c["passed"]),
        "checks": checks,
    }
