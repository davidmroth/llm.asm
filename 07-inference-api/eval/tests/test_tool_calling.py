"""One behavior per test for model and engine tool-calling scores."""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

EVAL_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(EVAL_DIR))

from tool_calling import (
    has_unmatched_shell_quote,
    score_completion,
    score_dashboard_request,
    score_transcript,
    transcript_failures,
)


def completion_with_call(name: str, arguments: dict) -> dict:
    return {
        "choices": [
            {
                "finish_reason": "tool_calls",
                "message": {
                    "role": "assistant",
                    "tool_calls": [
                        {
                            "id": "call_1",
                            "type": "function",
                            "function": {
                                "name": name,
                                "arguments": json.dumps(arguments),
                            },
                        }
                    ],
                },
            }
        ]
    }


class ToolCallingScoreTests(unittest.TestCase):
    def test_it_passes_a_declared_read_with_offset_and_limit(self) -> None:
        failures = score_completion(
            completion_with_call(
                "read",
                {"path": "src/game/units/UnitType.ts", "offset": 130, "limit": 20},
            )
        )
        self.assertEqual(failures, [])

    def test_it_fails_an_unexpected_read_argument(self) -> None:
        failures = score_completion(
            completion_with_call(
                "read",
                {"path": "src/game/units/UnitType.ts", "file": "src/game/units/UnitType.ts"},
            )
        )
        self.assertEqual(failures, ["unexpected_tool_argument"])

    def test_it_fails_http_502_unexpected_tool_argument(self) -> None:
        failures = score_completion(
            {"error": {"message": "unexpected tool argument"}},
            status=502,
            thinking_exhausted=True,
        )
        self.assertEqual(failures, ["unexpected_tool_argument"])

    def test_it_fails_wrap_up_length_stall_with_no_tool_call(self) -> None:
        failures = score_completion(
            {
                "choices": [
                    {
                        "finish_reason": "length",
                        "message": {
                            "role": "assistant",
                            "content": "RangedVolley CatchUpBonus " * 20,
                        },
                    }
                ]
            },
            thinking_exhausted=True,
        )
        self.assertEqual(
            failures,
            ["length_without_tool_call", "thinking_exhausted_without_tool"],
        )

    def test_it_fails_an_unmatched_bash_quote(self) -> None:
        command = "python3 -c \"print('spawn')"
        self.assertTrue(has_unmatched_shell_quote(command))
        failures = score_completion(completion_with_call("bash", {"command": command}))
        self.assertEqual(failures, ["unmatched_shell_quote"])

    def test_it_passes_a_quoted_bash_command(self) -> None:
        failures = score_completion(
            completion_with_call("bash", {"command": "python3 -c \"print('spawn')\""})
        )
        self.assertEqual(failures, [])

    def test_dashboard_request_3744_shape_fails(self) -> None:
        failures = score_dashboard_request(
            {
                "id": 3744,
                "status": "ok",
                "generated": 16384,
                "calls": 0,
                "reasoning": {"exhausted": True},
            }
        )
        self.assertEqual(
            failures,
            ["length_without_tool_call", "thinking_exhausted_without_tool"],
        )

    def test_dashboard_request_3727_shape_fails(self) -> None:
        failures = score_dashboard_request(
            {
                "id": 3727,
                "status": "error",
                "generated": 8743,
                "calls": 0,
                "reasoning": {"exhausted": True},
            }
        )
        self.assertEqual(
            failures,
            ["tool_call_rejected", "thinking_exhausted_without_tool"],
        )

    def test_transcript_fails_a_rejected_read_and_unmatched_shell(self) -> None:
        scored = score_transcript(
            [
                {"type": "human", "text": "inspect units"},
                {
                    "type": "tool",
                    "action": "Read",
                    "status": "failed",
                    "rawCall": {
                        "name": "read",
                        "arguments": {"path": "src/game/units/UnitType.ts", "offset": 130},
                    },
                    "rawResult": {"isError": True},
                },
                {
                    "type": "tool",
                    "action": "Shell",
                    "status": "failed",
                    "rawCall": {
                        "name": "bash",
                        "arguments": {"command": "python3 -c \"print('spawn')"},
                    },
                    "rawResult": {"isError": True},
                },
            ]
        )
        self.assertEqual(
            transcript_failures(scored),
            [
                "turn 1: tool_execution_failed",
                "turn 1: unmatched_shell_quote",
            ],
        )


if __name__ == "__main__":
    unittest.main()
