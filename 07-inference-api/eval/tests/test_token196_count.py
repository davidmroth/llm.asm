"""Token 196 counts stay rejected even when a later read is correct."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from token196_count import (
    MATCH_TOKEN,
    MISS_TOKEN,
    TokenCountError,
    format_summary,
    main,
    read_tokens,
    score_log,
    summarize,
)


def _log(*, cold: int, warm: int, parallel: int) -> str:
    return (
        f"Cold token: {cold}\n"
        f"Prefill     : 4096 prompt tokens (1202.25 tok/s, TTFT 3406.93 ms)\n"
        f"Warm parallel: {parallel}\n"
        f"First token: {warm}\n"
    )


class Token196CountTests(unittest.TestCase):
    def test_it_reads_cold_and_warm_tokens(self) -> None:
        cold, warm, parallel = read_tokens(_log(cold=MATCH_TOKEN, warm=MATCH_TOKEN, parallel=1))
        self.assertEqual((cold, warm, parallel), (MATCH_TOKEN, MATCH_TOKEN, 1))

    def test_it_rejects_a_log_without_tokens(self) -> None:
        with self.assertRaises(TokenCountError):
            read_tokens("Prefill only\n")

    def test_it_rejects_concatenated_attempts(self) -> None:
        with self.assertRaisesRegex(TokenCountError, "duplicate or invalid Cold token"):
            read_tokens(_log(cold=MATCH_TOKEN, warm=MATCH_TOKEN, parallel=1) * 2)

    def test_release_check_requires_both_passes_on_the_requested_schedule(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "split.log"
            for cold, warm, chunk, expected in ((1, 1, 8192, 0), (0, 1, 8192, 1),
                                               (1, 0, 8192, 1), (1, 1, 4096, 1)):
                with self.subTest(cold=cold, warm=warm, chunk=chunk):
                    path.write_text(f"Chunk size  : {chunk}\nCold parallel: {cold}\n"
                                    + _log(cold=MATCH_TOKEN, warm=MATCH_TOKEN, parallel=warm))
                    self.assertEqual(main(["--require-chunk", "8192", "--split", str(path)]), expected)

    def test_token_196_is_a_miss_even_if_the_other_pass_matches(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "split.log"
            path.write_text(_log(cold=MISS_TOKEN, warm=MATCH_TOKEN, parallel=1))
            row = score_log(path)
        self.assertTrue(row["miss"])
        self.assertFalse(row["cold_ok"])
        self.assertTrue(row["warm_ok"])

    def test_a_later_good_read_does_not_hide_an_earlier_196(self) -> None:
        rows = [
            {"path": "a.log", "cold": MISS_TOKEN, "warm": MISS_TOKEN, "parallel": 1,
             "cold_ok": False, "warm_ok": False, "miss": True},
            {"path": "b.log", "cold": MATCH_TOKEN, "warm": MATCH_TOKEN, "parallel": 1,
             "cold_ok": True, "warm_ok": True, "miss": False},
        ]
        counts = summarize(rows)
        self.assertEqual(counts["token_196"], 1)
        self.assertEqual(counts["both_ok"], 1)
        text = format_summary("split", rows)
        self.assertIn("split token 196: 1/2", text)

    def test_cli_fails_when_split_returned_196(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            serial = Path(tmp) / "serial.log"
            split = Path(tmp) / "split.log"
            serial.write_text(_log(cold=MATCH_TOKEN, warm=MATCH_TOKEN, parallel=0))
            split.write_text(_log(cold=MISS_TOKEN, warm=MISS_TOKEN, parallel=1))
            status = main(["--serial", str(serial), "--split", str(split)])
        self.assertEqual(status, 1)


if __name__ == "__main__":
    unittest.main()
