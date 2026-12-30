"""HTTP server that serves dashboard pages and proxies live API data."""

from __future__ import annotations

import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

from dashboard.assets import AssetStore
from dashboard.config import Settings, load_settings
from dashboard.proxy import proxy_http, proxy_websocket, websocket_request_bytes
from dashboard.routes import classify, is_websocket_upgrade


class DashboardServer(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.assets = AssetStore(settings.asset_dir)
        super().__init__((settings.bind_addr, settings.port), DashboardHandler)


class DashboardHandler(BaseHTTPRequestHandler):
    server: DashboardServer

    def do_GET(self) -> None:
        self._dispatch()

    def do_HEAD(self) -> None:
        self._dispatch()

    def do_POST(self) -> None:
        self._dispatch()

    def log_message(self, format: str, *args: Any) -> None:
        sys.stderr.write("%s - %s\n" % (self.address_string(), format % args))

    def _dispatch(self) -> None:
        route = classify(self.path)
        if route.kind == "redirect":
            self._redirect(route.redirect_to or "/dashboard")
            return
        if route.kind == "static":
            self._serve_static(route.asset_name or "", route.content_type or "application/octet-stream")
            return
        if route.kind == "proxy":
            self._proxy(route.path, route.query)
            return
        self._send(404, [("Content-Type", "text/plain; charset=utf-8")], b"not found")

    def _serve_static(self, asset_name: str, content_type: str) -> None:
        try:
            payload = self.server.assets.read(asset_name)
        except FileNotFoundError:
            self._send(404, [("Content-Type", "text/plain; charset=utf-8")], b"missing asset")
            return
        headers = [
            ("Content-Type", content_type),
            ("Cache-Control", "no-store"),
        ]
        self._send(200, headers, payload)

    def _proxy(self, path: str, query: str) -> None:
        headers = {key.lower(): value for key, value in self.headers.items()}
        if path == "/dashboard/scorecard/ws" and is_websocket_upgrade(headers):
            request_bytes = websocket_request_bytes(
                self.command,
                path,
                query,
                self.headers.items(),
                self.server.settings,
            )
            self.close_connection = True
            proxy_websocket(self.connection, self.server.settings, request_bytes)
            return
        length = int(self.headers.get("Content-Length", "0") or 0)
        body = self.rfile.read(length) if length else b""
        try:
            status, response_headers, payload = proxy_http(
                self.server.settings,
                self.command,
                path,
                query,
                self.headers.items(),
                body,
            )
        except OSError as err:
            message = f"upstream unavailable: {err}".encode("utf-8")
            self._send(502, [("Content-Type", "text/plain; charset=utf-8")], message)
            return
        self._send(status, response_headers, payload)

    def _redirect(self, location: str) -> None:
        self._send(308, [("Location", location)], b"")

    def _send(self, status: int, headers: list[tuple[str, str]], payload: bytes) -> None:
        self.send_response(status)
        for key, value in headers:
            self.send_header(key, value)
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(payload)


def serve(settings: Settings | None = None) -> None:
    runtime = settings or load_settings()
    server = DashboardServer(runtime)
    print(
        f"dashboard at http://{runtime.bind_addr}:{server.server_address[1]} "
        f"upstream {runtime.upstream}",
        flush=True,
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


def main() -> None:
    serve()


if __name__ == "__main__":
    main()
