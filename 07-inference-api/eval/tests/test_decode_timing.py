"""The decode timing check keeps token 248046 and both write-stage lines."""

from __future__ import annotations

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from decode_timing import MATCH_TOKEN, describe, parse_decode_log, score_failures

SCRIPT = Path(__file__).resolve().parents[1] / "decode_timing.py"
RUNNER = Path(__file__).resolve().parents[1] / "run-decode-timing.sh"


def _log(
    *,
    token: int = MATCH_TOKEN,
    tok_s: float = 33.10,
    tokens: int = 64,
    gpu0_wait: int = 770,
    gpu1_wait: int = 800,
) -> str:
    return f"""Prefill     : 4096 prompt tokens (1152.38 tok/s, TTFT 3554.00 ms)
First token: {token}
Decode speed: {tok_s:.2f} tok/s (30.21 ms/tok, {tokens} tokens)
Write GPU 0 ns: 10 20 30 40 {gpu0_wait}
Write GPU 1 ns: 11 21 31 41 {gpu1_wait}
Expert hits : 90.84% (56628/62335, 5707 HtoD loads)
"""


class DecodeTimingTests(unittest.TestCase):
    def test_a_matching_log_names_card_wait(self) -> None:
        report = parse_decode_log(_log())
        self.assertEqual(score_failures(report), [])
        self.assertIn("GPU 0: largest card wait", describe(report))
        self.assertIn("GPU 1: largest card wait", describe(report))
        self.assertIn("expert hits: 90.84%", describe(report))
        self.assertIn("serial remainder:", describe(report))

    def test_pair_routes_are_reported_when_present(self) -> None:
        report = parse_decode_log(_log() + "Pair routes : gpu0 240 gpu1 240\n")
        self.assertEqual(report.pair_gpu0, 240)
        self.assertEqual(report.pair_gpu1, 240)
        self.assertIn("pair routes: gpu0 240 gpu1 240", describe(report))

    def test_a_wrong_token_is_not_a_baseline(self) -> None:
        report = parse_decode_log(_log(token=196))
        self.assertEqual(score_failures(report), ["first token 196, want 248046"])

    def test_a_short_decode_is_not_a_baseline(self) -> None:
        report = parse_decode_log(_log(tokens=8))
        self.assertEqual(score_failures(report), ["decode tokens 8, want at least 32"])

    def test_missing_write_stages_are_rejected(self) -> None:
        text = _log().replace("Write GPU 1 ns: 11 21 31 41 800\n", "")
        with self.assertRaisesRegex(Exception, "missing Write GPU"):
            parse_decode_log(text)

    def test_command_accepts_a_matching_log(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            log = Path(directory) / "decode.txt"
            log.write_text(_log())
            check = subprocess.run(
                [sys.executable, str(SCRIPT), str(log)],
                capture_output=True,
                text=True,
                check=False,
            )
        self.assertEqual(check.returncode, 0)
        self.assertIn("decode: 33.10 tok/s", check.stdout)

    def test_runner_keeps_writing_after_the_end_token(self) -> None:
        text = RUNNER.read_text(encoding="utf-8")
        self.assertIn("--force-tokens", text)
        self.assertIn("--bench-prefill 4096", text)

    def test_command_rejects_a_wrong_token(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            log = Path(directory) / "decode.txt"
            log.write_text(_log(token=196))
            check = subprocess.run(
                [sys.executable, str(SCRIPT), str(log)],
                capture_output=True,
                text=True,
                check=False,
            )
        self.assertEqual(check.returncode, 1)
        self.assertIn("want 248046", check.stderr)


if __name__ == "__main__":
    unittest.main()
