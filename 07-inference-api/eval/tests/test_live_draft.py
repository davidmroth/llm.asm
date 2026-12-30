"""Causal live-chat drafts never read uncommitted tokens."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from live_draft import (
    prompt_draft,
    prompt_draft_indexed,
    remember_suffixes,
    score_draft,
    score_live_turns,
    summarize,
)


class LiveDraftTests(unittest.TestCase):
    def test_it_never_reads_uncommitted_tokens(self) -> None:
        history = [1, 2, 1, 2, 99, 100]
        self.assertEqual(prompt_draft(history, 3), [])
        self.assertEqual(prompt_draft(history, 4), [1, 2])

    def test_it_prefers_the_longest_then_latest_suffix(self) -> None:
        history = [1, 2, 3, 4, 1, 2, 3, 5, 2, 3, 6, 1, 2, 3]
        self.assertEqual(prompt_draft(history, 14)[0], 5)

    def test_it_stops_at_the_first_rejection(self) -> None:
        score = score_draft([1, 2, 3, 4, 5, 1], [2, 3, 9, 5, 6])
        self.assertEqual(score.rounds, 3)
        self.assertEqual(score.accepted, 1)
        self.assertEqual(score.proposed, 3)
        self.assertEqual(score.verified, 6)

    def test_it_commits_the_bonus_token_after_a_full_match(self) -> None:
        score = score_draft([1, 2, 3, 4, 5, 1], [2, 3, 4, 5, 6])
        self.assertEqual(score.rounds, 1)
        self.assertEqual(score.accepted, 3)
        self.assertEqual(score.verified, 4)

    def test_it_counts_rounds_with_no_match(self) -> None:
        score = score_draft([], [1, 2, 3, 4])
        self.assertEqual(score.rounds, 3)
        self.assertEqual(score.proposed, 0)
        self.assertEqual(score.accepted, 0)

    def test_a_longer_history_can_see_an_earlier_repeat(self) -> None:
        prompt = [7, 8, 9, 10] + [0] * 20 + [7, 8]
        short = prompt_draft(prompt, len(prompt), history_limit=8)
        long = prompt_draft(prompt, len(prompt), history_limit=32)
        self.assertEqual(short, [])
        self.assertEqual(long[:2], [9, 10])

    def test_it_skips_turns_below_the_live_context(self) -> None:
        tokens = list(range(200))
        rows = score_live_turns(tokens, [{"id": 1, "prompt": 50, "generated": 20}])
        self.assertEqual(rows, [])

    def test_the_indexed_lookup_matches_the_backward_scan(self) -> None:
        history = [1, 2, 3, 4, 1, 2, 3, 5, 2, 3, 6, 1, 2, 3, 5, 9, 1, 2, 3]
        suffix_ends: dict[tuple[int, ...], list[int]] = {}
        for known in range(2, len(history) + 1):
            self.assertEqual(
                prompt_draft(history, known, history_limit=32),
                prompt_draft_indexed(history, known, suffix_ends, history_limit=32),
            )
            remember_suffixes(history, known, suffix_ends, 0)

    def test_a_longer_required_suffix_skips_short_repeats(self) -> None:
        history = [1, 2, 9, 1, 2]
        self.assertEqual(prompt_draft(history, 5, min_suffix=2), [9, 1, 2])
        self.assertEqual(prompt_draft(history, 5, min_suffix=3), [])

    def test_it_scores_only_the_saved_generated_prefix(self) -> None:
        prompt = [1, 2, 3, 4, 5, 1]
        outputs = [2, 3, 4, 5, 6, 7]
        tokens = prompt + outputs
        rows = score_live_turns(
            tokens,
            [{"id": 9, "prompt": 110_080, "generated": 6}],
        )
        self.assertEqual(rows, [])
        live_prompt = [1] * 110_080
        live_prompt[-6:] = prompt
        live_tokens = live_prompt + outputs[:4]
        rows = score_live_turns(
            live_tokens,
            [{"id": 9, "prompt": 110_080, "generated": 6}],
        )
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0].scored_outputs, 4)
        summary = summarize(rows)
        self.assertEqual(summary["turns"], 1)
        self.assertGreater(summary["tokens_per_round"], 1.0)


if __name__ == "__main__":
    unittest.main()
