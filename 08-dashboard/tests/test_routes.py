"""Route classification for the standalone dashboard."""

from __future__ import annotations

import unittest

from dashboard.routes import classify, is_websocket_upgrade


class RouteTests(unittest.TestCase):
    def test_health_page_is_served_locally(self) -> None:
        route = classify("/dashboard")
        self.assertEqual(route.kind, "static")
        self.assertEqual(route.asset_name, "dashboard.html")

    def test_requests_page_reuses_the_dashboard_document(self) -> None:
        route = classify("/dashboard/requests")
        self.assertEqual(route.kind, "static")
        self.assertEqual(route.asset_name, "dashboard.html")

    def test_query_strings_do_not_change_static_assets(self) -> None:
        route = classify("/dashboard/nav.js?v=18")
        self.assertEqual(route.kind, "static")
        self.assertEqual(route.asset_name, "nav.js")
        self.assertEqual(route.query, "v=18")

    def test_live_data_is_proxied(self) -> None:
        route = classify("/dashboard/data?page=1&filter=all")
        self.assertEqual(route.kind, "proxy")
        self.assertEqual(route.path, "/dashboard/data")
        self.assertEqual(route.query, "page=1&filter=all")

    def test_scorecard_run_detail_is_proxied(self) -> None:
        route = classify("/dashboard/scorecard/runs/run-1")
        self.assertEqual(route.kind, "proxy")

    def test_expert_cache_data_is_proxied(self) -> None:
        route = classify("/dashboard/expert-cache/data")
        self.assertEqual(route.kind, "proxy")
        self.assertEqual(route.path, "/dashboard/expert-cache/data")

    def test_decode_timing_routes(self) -> None:
        route = classify("/dashboard/decode-timing/data?request=7")
        self.assertEqual((route.kind, route.query), ("proxy", "request=7"))
        script = classify("/dashboard/model/decode-timing.js")
        self.assertEqual(script.asset_name, "model/decode-timing.js")

    def test_prefill_timing_routes(self) -> None:
        route = classify("/dashboard/prefill-timing/data?request=7")
        self.assertEqual((route.kind, route.query), ("proxy", "request=7"))
        for name in ("tabs", "timing-view", "prefill-timing"):
            script = classify(f"/dashboard/model/{name}.js")
            self.assertEqual(script.asset_name, f"model/{name}.js")

    def test_vision_timing_routes(self) -> None:
        route = classify("/dashboard/vision-timing/data")
        self.assertEqual(route.kind, "proxy")
        script = classify("/dashboard/model/vision-timing.js")
        self.assertEqual(script.asset_name, "model/vision-timing.js")

    def test_legacy_requests_path_redirects(self) -> None:
        route = classify("/requests")
        self.assertEqual(route.kind, "redirect")
        self.assertEqual(route.redirect_to, "/dashboard/requests")

    def test_unknown_path_is_missing(self) -> None:
        self.assertEqual(classify("/v1/models").kind, "missing")

    def test_websocket_upgrade_requires_both_headers(self) -> None:
        self.assertTrue(
            is_websocket_upgrade({"upgrade": "websocket", "connection": "Upgrade"})
        )
        self.assertFalse(is_websocket_upgrade({"upgrade": "websocket", "connection": "keep-alive"}))


if __name__ == "__main__":
    unittest.main()
