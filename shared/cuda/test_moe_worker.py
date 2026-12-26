"""Exercise negotiated and legacy clients on one real framed worker loop."""
import os
import struct
import subprocess
import sys
import unittest


def words(*values):
    return struct.pack(f"<{len(values)}I", *values)


def run_worker(measured, requests):
    process = subprocess.run(
        [*sys.argv[1:], "model", "ple", "--dual-gpu"],
        input=requests,
        capture_output=True,
        env={**os.environ, "ASM_MOE_V1": str(int(measured))},
        check=True,
        timeout=10,
    )
    return process.stdout


PROMPT = words(1, 1) + b"a" + words(0)
GENERATE = PROMPT + words(1, 1, 0)
OUTPUT = words(2, 0, 0xfffffffb, 2) + b"x"
HEADER = b"Q4W4" + words(524288 | (1 << 31))
TRAILER = b"MOE1" + words(98624)


class WorkerAccountingTests(unittest.TestCase):
    def test_legacy_grants_have_no_trailer(self):
        self.assertEqual(run_worker(False, GENERATE * 2), b"Q4W4" + words(524288) + OUTPUT * 2)

    def test_zero_grant_drains_one_account_and_resets_the_next(self):
        response = run_worker(True, PROMPT + words(0) + GENERATE)
        prefix = HEADER + words(2, 0) + TRAILER + bytes(98624) + OUTPUT + TRAILER
        self.assertEqual(response[:len(prefix)], prefix)
        payload = response[len(prefix):]
        self.assertEqual(len(payload), 98624)
        self.assertEqual(struct.unpack_from("<QQ", payload, 40), (1, 0))
        self.assertEqual(struct.unpack_from("<QQ", payload, 200), (1, 1))
        self.assertEqual(struct.unpack_from("<II", payload, 320), (1, 1))

    def test_forced_end_token_writes_trailer_after_stop(self):
        response = run_worker(True, PROMPT + words(1, 0x80000000 | 248046))
        prefix = HEADER + words(2, 0, 0xfffffffb, 0) + TRAILER
        self.assertEqual(response[:len(prefix)], prefix)
        self.assertEqual(len(response), len(prefix) + 98624)

    def test_rejected_prompt_has_no_account(self):
        self.assertEqual(run_worker(True, words(1, 0)), HEADER + words(0))


if __name__ == "__main__":
    unittest.main(argv=sys.argv[:1])
