"""Copied dashboard assets stay inside the public directory."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from dashboard.assets import AssetStore


PUBLIC = Path(__file__).resolve().parent.parent / "public"


class AssetStoreTests(unittest.TestCase):
    def test_copied_pages_are_readable(self) -> None:
        store = AssetStore(PUBLIC)
        html = store.read("dashboard.html").decode("utf-8")
        self.assertIn("/dashboard/data", html)
        self.assertIn("Recent requests", store.read("dashboard.html").decode("utf-8"))
        self.assertIn("/dashboard/scorecard.js", store.read("scorecard.html").decode("utf-8"))
        self.assertIn("/dashboard/model/view.js", store.read("model.html").decode("utf-8"))
        model_html = store.read("model.html").decode("utf-8")
        self.assertIn("id=\"expert-cache-section\"", model_html)
        model_js = store.read("model/view.js").decode("utf-8")
        self.assertIn("/dashboard/expert-cache/data", model_js)
        self.assertIn("function renderExpertCache(", model_js)
        scorecard_js = store.read("scorecard.js").decode("utf-8")
        self.assertIn("function triggerGroup(", scorecard_js)
        self.assertIn("test.trigger_id || test.run_id", scorecard_js)
        self.assertIn("expandedGroups", scorecard_js)
        self.assertIn("function followLiveRun(", scorecard_js)
        self.assertIn("function overlayLiveTests(", scorecard_js)
        self.assertIn("function liveBanner(", scorecard_js)
        self.assertNotIn("test.suite_id || test.group", scorecard_js)
        scorecard_html = store.read("scorecard.html").decode("utf-8")
        self.assertIn("href=\"/dashboard/scorecard\"", scorecard_html)
        self.assertIn("id=\"run-suite\"", scorecard_html)
        self.assertIn(">Run</button>", scorecard_html)
        self.assertIn("id=\"suite-select\"", scorecard_html)
        self.assertNotIn("id=\"test-select\"", scorecard_html)
        self.assertNotIn("id=\"show-suite-runs\"", scorecard_html)

    def test_store_rejects_paths_outside_the_asset_directory(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            store = AssetStore(Path(raw))
            with self.assertRaises(FileNotFoundError):
                store.read("../secret.txt")


if __name__ == "__main__":
    unittest.main()
