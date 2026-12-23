"""One behavior per test for the production-shaped agent-loop gate."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

EVAL_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(EVAL_DIR))

from agent_loop import (
    AgentTurnEvidence,
    ToolUse,
    score_agent_turn,
    score_dashboard_request,
    score_transcript,
    transcript_failures,
)


def looping_text() -> str:
    sentence = "the tree is in a half-broken state and the build is failing"
    return " ".join([sentence] * 12)


class AgentLoopScoreTests(unittest.TestCase):
    def test_it_fails_a_repeated_twelve_word_loop(self) -> None:
        failures = score_agent_turn(AgentTurnEvidence(answers=[looping_text()]))
        self.assertEqual(failures, ["answer_repetition_loop"])

    def test_it_passes_a_short_nonrepeating_answer(self) -> None:
        failures = score_agent_turn(
            AgentTurnEvidence(
                answers=["Removed the second hasRoutedOffField declaration."],
                tools=[ToolUse(name="edit", path="src/game/victory/RoutWin.ts")],
                repair_complete=True,
            )
        )
        self.assertEqual(failures, [])

    def test_it_fails_when_generation_hits_the_output_cap(self) -> None:
        failures = score_agent_turn(
            AgentTurnEvidence(generated_tokens=16384, max_tokens=16384)
        )
        self.assertEqual(failures, ["output_cap"])

    def test_it_fails_when_thinking_exhausts_with_no_tool_call(self) -> None:
        failures = score_agent_turn(
            AgentTurnEvidence(thinking_exhausted=True, tools=[])
        )
        self.assertEqual(failures, ["thinking_exhausted_without_tool"])

    def test_it_fails_three_reads_of_the_same_file_with_no_edit(self) -> None:
        path = "src/game/victory/RoutWin.ts"
        failures = score_agent_turn(
            AgentTurnEvidence(
                tools=[
                    ToolUse(name="read", path=path),
                    ToolUse(name="read", path=path),
                    ToolUse(name="read", path=path),
                ]
            )
        )
        self.assertEqual(failures, ["stalled_reread"])

    def test_it_passes_a_read_followed_by_an_edit_of_that_file(self) -> None:
        path = "src/game/victory/RoutWin.ts"
        failures = score_agent_turn(
            AgentTurnEvidence(
                tools=[
                    ToolUse(name="read", path=path),
                    ToolUse(name="read", path=path),
                    ToolUse(name="read", path=path),
                    ToolUse(name="edit", path=path),
                ],
                repair_complete=True,
            )
        )
        self.assertEqual(failures, [])

    def test_it_fails_an_incomplete_repair(self) -> None:
        failures = score_agent_turn(AgentTurnEvidence(repair_complete=False))
        self.assertEqual(failures, ["repair_incomplete"])

    def test_dashboard_request_2538_shape_fails(self) -> None:
        failures = score_dashboard_request(
            {
                "id": 2538,
                "generated": 16384,
                "calls": 0,
                "reasoning": {"exhausted": True},
            }
        )
        self.assertEqual(
            failures,
            ["output_cap", "thinking_exhausted_without_tool"],
        )

    def test_transcript_groups_tools_under_the_human_turn(self) -> None:
        scored = score_transcript(
            [
                {"type": "human", "text": "proceed"},
                {
                    "type": "tool",
                    "action": "Read",
                    "filename": "src/game/victory/RoutWin.ts",
                    "rawCall": {"name": "read", "arguments": {"path": "src/game/victory/RoutWin.ts"}},
                    "rawResult": {"isError": False},
                    "status": "completed",
                },
                {"type": "assistant", "text": looping_text()},
            ]
        )
        self.assertEqual(transcript_failures(scored), ["turn 1: answer_repetition_loop"])
