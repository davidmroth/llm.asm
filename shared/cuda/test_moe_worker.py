"""Exercise negotiated and legacy clients on one real framed worker loop."""
import os
import struct
import subprocess
import sys
import unittest


def words(*values):
    return struct.pack(f"<{len(values)}I", *values)


def run_worker(measured, requests, evict=False, timing=False, prefill=False, vision=False,
               gpu_experts_only=False):
    env = {**os.environ, "ASM_MOE_V1": str(int(measured)),
           "ASM_DECODE_TIMING_V1": str(int(timing)),
           "ASM_PREFILL_TIMING_V1": str(int(prefill)),
           "ASM_VISION_PARK_V1": str(int(vision)),
           "ASM_GPU_EXPERTS_ONLY": str(int(gpu_experts_only))}
    if evict:
        env["ASM_MOE_EVICT_V1"] = "1"
    process = subprocess.run(
        [*sys.argv[1:], "model", "ple", "--dual-gpu"],
        input=requests,
        capture_output=True,
        env=env,
        check=True,
        timeout=10,
    )
    return process.stdout


PROMPT = words(1, 1) + b"a" + words(0)
GENERATE = PROMPT + words(1, 1, 0)
OUTPUT = words(2, 0, 0xfffffffb, 2) + b"x"
HEADER = b"Q4W4" + words(524288 | (1 << 31))
EVICT_HEADER = b"Q4W4" + words(524288 | (1 << 31) | (1 << 30))
TRAILER = b"MOE1" + words(98624)
EVICT_TRAILER = b"EVC1" + words(98304)
TIMING_HEADER = b"Q4W4" + words(524288 | (1 << 31) | (1 << 28))
TIMING_TRAILER = b"DEC1" + words(288)
PREFILL_HEADER = b"Q4W4" + words(524288 | (1 << 31) | (1 << 28) | (1 << 27))
PREFILL_TRAILER = b"PRE1" + words(312)
VISION_HEADER = b"Q4W4" + words(524288 | (1 << 31) | (1 << 26))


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

    def test_evict_capability_emits_evc1_trailer_after_moe1(self):
        response = run_worker(True, PROMPT + words(1, 0x80000000 | 248046), evict=True)
        prefix = EVICT_HEADER + words(2, 0, 0xfffffffb, 0) + TRAILER
        self.assertEqual(response[:len(prefix)], prefix)
        evc_offset = len(prefix) + 98624
        self.assertEqual(response[evc_offset:evc_offset + len(EVICT_TRAILER)], EVICT_TRAILER)
        self.assertEqual(len(response), evc_offset + len(EVICT_TRAILER) + 98304)

    def test_evict_env_without_moe_v1_stays_legacy(self):
        self.assertEqual(
            run_worker(False, GENERATE, evict=True),
            b"Q4W4" + words(524288) + OUTPUT,
        )

    def test_decode_timing_precedes_moe1_and_resets_per_reply(self):
        response = run_worker(True, GENERATE + PROMPT + words(0), timing=True)
        start = len(TIMING_HEADER + OUTPUT)
        assert response[:start] == TIMING_HEADER + OUTPUT
        first, rest = self.split_timing(response[start:])
        assert first[0] == 1
        assert first[1] == sum(first[6:15]) + sum(first[21:30])
        assert first[20] == 4096
        assert rest[:8] == words(2, 0)
        second, rest = self.split_timing(rest[8:])
        assert second[0] == 0 and second[1] == 0
        assert rest == b""

    def test_skipped_reply_sends_an_empty_timing_report(self):
        skipped = words((1 << 27) | 1) + GENERATE[4:]
        response = run_worker(True, skipped + GENERATE, timing=True)
        start = len(TIMING_HEADER + OUTPUT)
        first, rest = self.split_timing(response[start:])
        self.assertEqual(first[0], 0)
        second, _ = self.split_timing(rest[len(OUTPUT):])
        self.assertEqual(second[0], 1)

    def test_prefill_timing_follows_dec1_and_resets_per_request(self):
        response = run_worker(True, GENERATE + PROMPT + words(0), timing=True, prefill=True)
        start = len(PREFILL_HEADER + OUTPUT)
        self.assertEqual(response[:start], PREFILL_HEADER + OUTPUT)
        first, rest = self.split_prefill(response[start:])
        self.assertEqual(first[0], 1)
        self.assertEqual(first[1], sum(first[7:13]) + sum(first[23:29]))
        self.assertEqual(first[21], 1)
        second, rest = self.split_prefill(rest[8:])
        self.assertEqual((second[0], second[1], second[21]), (0, 0, 0))
        self.assertEqual(rest, b"")

    def test_skipped_request_sends_an_empty_prefill_report(self):
        skipped = words((1 << 27) | 1) + GENERATE[4:]
        response = run_worker(True, skipped, timing=True, prefill=True)
        report, _ = self.split_prefill(response[len(PREFILL_HEADER + OUTPUT):])
        self.assertEqual(report[0], 0)

    def test_prefill_timing_needs_decode_timing(self):
        self.assertEqual(run_worker(True, words(1, 0), prefill=True), HEADER + words(0))

    def split_prefill(self, response):
        self.assertEqual(response[:8], TIMING_TRAILER)
        start = 8 + 288
        self.assertEqual(response[start:start + 8], PREFILL_TRAILER)
        report = struct.unpack_from("<39Q", response, start + 8)
        end = start + 8 + 312
        self.assertEqual(response[end:end + 8], TRAILER)
        return report, response[end + 8 + 98624:]

    def split_timing(self, response):
        assert response[:8] == TIMING_TRAILER
        report = struct.unpack_from("<36Q", response, 8)
        end = 8 + 288
        assert response[end:end + 8] == TRAILER
        return report, response[end + 8 + 98624:]

    def test_vision_park_and_restore_ack_without_starting_a_request(self):
        parked = run_worker(True, words(0xfffffff9, 0xfffffff8) + GENERATE, vision=True)
        self.assertEqual(parked[:len(VISION_HEADER)], VISION_HEADER)
        self.assertEqual(parked[len(VISION_HEADER):len(VISION_HEADER) + 8], words(1, 1))
        generated = parked[len(VISION_HEADER) + 8:]
        self.assertEqual(generated[:len(OUTPUT + TRAILER)], OUTPUT + TRAILER)
        self.assertEqual(len(generated), len(OUTPUT + TRAILER) + 98624)

    def test_request_while_gpu1_is_parked_is_rejected(self):
        parked = run_worker(
            True,
            words(0xfffffff9, 1, 0xfffffff8) + GENERATE,
            vision=True,
        )
        self.assertEqual(parked[:len(VISION_HEADER)], VISION_HEADER)
        self.assertEqual(parked[len(VISION_HEADER):len(VISION_HEADER) + 12], words(1, 0, 1))
        generated = parked[len(VISION_HEADER) + 12:]
        self.assertEqual(generated[:len(OUTPUT + TRAILER)], OUTPUT + TRAILER)
        self.assertEqual(len(generated), len(OUTPUT + TRAILER) + 98624)

    def test_gpu_experts_only_keeps_the_measured_generate_path(self):
        response = run_worker(True, GENERATE, gpu_experts_only=True)
        prefix = HEADER + OUTPUT + TRAILER
        self.assertEqual(response[:len(prefix)], prefix)
        self.assertEqual(len(response), len(prefix) + 98624)

    def test_decode_timing_without_moe_v1_stays_legacy(self):
        self.assertEqual(
            run_worker(False, GENERATE, timing=True),
            b"Q4W4" + words(524288) + OUTPUT,
        )


if __name__ == "__main__":
    unittest.main(argv=sys.argv[:1])
