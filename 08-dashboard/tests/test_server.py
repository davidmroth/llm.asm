"""The dashboard server serves copied pages and proxies API traffic."""

from __future__ import annotations

import json
import threading
import unittest
from http.client import HTTPConnection
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from dashboard.config import Settings
from dashboard.server import DashboardServer


PUBLIC = Path(__file__).resolve().parent.parent / "public"


class FakeApi(BaseHTTPRequestHandler):
    last_path = ""
    last_body = b""

    def do_GET(self) -> None:
        FakeApi.last_path = self.path
        if self.path.startswith("/dashboard/data"):
            payload = json.dumps({"model": "mock", "view": {"page": 1}}).encode("utf-8")
            self._send(200, "application/json", payload)
            return
        if self.path == "/dashboard/metrics" or self.path == "/metrics":
            self._send(200, "text/plain", b"inference_ok 1\n")
            return
        if self.path == "/health":
            self._send(200, "text/plain", b"")
            return
        self._send(404, "text/plain", b"missing")

    def do_POST(self) -> None:
        length = int(self.headers.get("Content-Length", "0") or 0)
        FakeApi.last_body = self.rfile.read(length)
        FakeApi.last_path = self.path
        self._send(200, "application/json", b'{"status":"started"}')

    def log_message(self, format: str, *args: object) -> None:
        return

    def _send(self, status: int, content_type: str, payload: bytes) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)


class DashboardServerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.api = ThreadingHTTPServer(("127.0.0.1", 0), FakeApi)
        cls.api_thread = threading.Thread(target=cls.api.serve_forever, daemon=True)
        cls.api_thread.start()
        api_port = cls.api.server_address[1]
        settings = Settings(
            bind_addr="127.0.0.1",
            port=0,
            upstream=f"http://127.0.0.1:{api_port}",
            asset_dir=PUBLIC,
        )
        cls.dashboard = DashboardServer(settings)
        cls.dash_thread = threading.Thread(target=cls.dashboard.serve_forever, daemon=True)
        cls.dash_thread.start()
        cls.dash_port = cls.dashboard.server_address[1]

    @classmethod
    def tearDownClass(cls) -> None:
        cls.dashboard.shutdown()
        cls.api.shutdown()
        cls.dashboard.server_close()
        cls.api.server_close()

    def request(self, method: str, path: str, body: bytes | None = None) -> tuple[int, dict[str, str], bytes]:
        connection = HTTPConnection("127.0.0.1", self.dash_port, timeout=5)
        headers = {"Content-Type": "application/json"} if body is not None else {}
        connection.request(method, path, body=body, headers=headers)
        response = connection.getresponse()
        payload = response.read()
        header_map = {key.lower(): value for key, value in response.getheaders()}
        status = response.status
        connection.close()
        return status, header_map, payload

    def test_dashboard_page_is_the_copied_html(self) -> None:
        status, headers, payload = self.request("GET", "/dashboard")
        self.assertEqual(status, 200)
        self.assertIn("text/html", headers["content-type"])
        self.assertIn(b"/dashboard/data", payload)
        self.assertIn(b"Inference health", payload)

    def test_live_data_is_forwarded_with_query_string(self) -> None:
        status, _, payload = self.request("GET", "/dashboard/data?page=2&filter=issues")
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(payload)["model"], "mock")
        self.assertEqual(FakeApi.last_path, "/dashboard/data?page=2&filter=issues")

    def test_scorecard_launch_is_forwarded(self) -> None:
        status, _, payload = self.request(
            "POST",
            "/dashboard/scorecard/launch",
            b'{"suite_id":"eval-checks"}',
        )
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(payload)["status"], "started")
        self.assertEqual(FakeApi.last_path, "/dashboard/scorecard/launch")
        self.assertEqual(FakeApi.last_body, b'{"suite_id":"eval-checks"}')

    def test_root_redirects_to_dashboard(self) -> None:
        status, headers, _ = self.request("GET", "/")
        self.assertEqual(status, 308)
        self.assertEqual(headers["location"], "/dashboard")

    def test_unknown_api_route_is_not_exposed(self) -> None:
        status, _, payload = self.request("GET", "/v1/models")
        self.assertEqual(status, 404)
        self.assertEqual(payload, b"not found")


if __name__ == "__main__":
    unittest.main()
