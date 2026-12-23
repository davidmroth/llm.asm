"""Fixture and local tool checks for the agent-loop repair task."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

EVAL_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(EVAL_DIR))

from agent_repair import (
    TARGET_FILE,
    copy_fixture,
    duplicate_export_count,
    edit_tool,
    fixture_text,
    repair_is_complete,
)


class AgentRepairFixtureTests(unittest.TestCase):
    def test_fixture_starts_with_a_duplicate_export(self) -> None:
        source = fixture_text(TARGET_FILE)
        self.assertEqual(duplicate_export_count(source), 2)
        self.assertIn("routLineZ", source)

    def test_removing_the_second_export_completes_the_repair(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            workspace = Path(tmp)
            copy_fixture(workspace)
            self.assertFalse(repair_is_complete(workspace))
            edit_tool(
                workspace,
                {
                    "path": TARGET_FILE,
                    "edits": [
                        {
                            "oldText": (
                                "export function hasRoutedOffField(unitZ: number, spawnZ: number): boolean {\n"
                                "  return unitZ <= routLineZ(spawnZ);\n"
                                "}\n"
                            ),
                            "newText": "",
                        }
                    ],
                },
            )
            self.assertTrue(repair_is_complete(workspace))
            source = (workspace / TARGET_FILE).read_text(encoding="utf-8")
            self.assertEqual(duplicate_export_count(source), 1)
