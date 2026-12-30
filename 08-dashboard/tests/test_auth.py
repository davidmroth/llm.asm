"""Upstream API key forwarding for the standalone dashboard."""

from __future__ import annotations

import unittest

from dashboard.config import Settings
from dashboard.proxy import _forward_headers, websocket_request_bytes
from pathlib import Path


PUBLIC = Path(__file__).resolve().parent.parent / "public"


class AuthForwardingTests(unittest.TestCase):
    def settings(self) -> Settings:
        return Settings(
            bind_addr="127.0.0.1",
            port=8081,
            upstream="http://127.0.0.1:8080",
            asset_dir=PUBLIC,
            api_key="secret-token",
        )

    def test_http_proxy_adds_bearer_token_when_browser_sends_none(self) -> None:
        headers = _forward_headers([("Accept", "application/json")], self.settings())
        self.assertEqual(headers["Authorization"], "Bearer secret-token")

    def test_http_proxy_keeps_an_existing_authorization_header(self) -> None:
        headers = _forward_headers([("Authorization", "Bearer from-browser")], self.settings())
        self.assertEqual(headers["Authorization"], "Bearer from-browser")

    def test_websocket_upgrade_adds_bearer_token(self) -> None:
        request = websocket_request_bytes(
            "GET",
            "/dashboard/scorecard/ws",
            "",
            [("Upgrade", "websocket"), ("Connection", "Upgrade")],
            self.settings(),
        )
        self.assertIn(b"Authorization: Bearer secret-token", request)


if __name__ == "__main__":
    unittest.main()
