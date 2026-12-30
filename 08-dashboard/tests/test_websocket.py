"""Scorecard websocket traffic is relayed to the inference API."""

from __future__ import annotations

import hashlib
import socket
import threading
import unittest
from base64 import b64encode
from pathlib import Path

from dashboard.config import Settings
from dashboard.server import DashboardServer


PUBLIC = Path(__file__).resolve().parent.parent / "public"
GUID = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"


class WebsocketRelayTests(unittest.TestCase):
    def test_scorecard_websocket_is_relayed(self) -> None:
        upstream = socket.socket()
        upstream.bind(("127.0.0.1", 0))
        upstream.listen(1)
        upstream_port = upstream.getsockname()[1]
        received: list[bytes] = []

        def serve_upstream() -> None:
            client, _ = upstream.accept()
            data = b""
            while b"\r\n\r\n" not in data:
                data += client.recv(4096)
            received.append(data)
            key = ""
            for line in data.decode("iso-8859-1").split("\r\n"):
                if line.lower().startswith("sec-websocket-key:"):
                    key = line.split(":", 1)[1].strip()
            accept = b64encode(hashlib.sha1((key + GUID).encode("ascii")).digest()).decode("ascii")
            client.sendall(
                (
                    "HTTP/1.1 101 Switching Protocols\r\n"
                    "Upgrade: websocket\r\n"
                    "Connection: Upgrade\r\n"
                    f"Sec-WebSocket-Accept: {accept}\r\n"
                    "\r\n"
                ).encode("ascii")
            )
            client.sendall(b"\x81\x05hello")
            client.close()

        thread = threading.Thread(target=serve_upstream, daemon=True)
        thread.start()
        settings = Settings(
            bind_addr="127.0.0.1",
            port=0,
            upstream=f"http://127.0.0.1:{upstream_port}",
            asset_dir=PUBLIC,
        )
        dashboard = DashboardServer(settings)
        dash_thread = threading.Thread(target=dashboard.serve_forever, daemon=True)
        dash_thread.start()
        try:
            client = socket.create_connection(("127.0.0.1", dashboard.server_address[1]), timeout=5)
            client.sendall(
                b"GET /dashboard/scorecard/ws HTTP/1.1\r\n"
                b"Host: 127.0.0.1\r\n"
                b"Upgrade: websocket\r\n"
                b"Connection: Upgrade\r\n"
                b"Sec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\n"
                b"Sec-WebSocket-Version: 13\r\n"
                b"\r\n"
            )
            response = b""
            while b"\r\n\r\n" not in response:
                response += client.recv(4096)
            self.assertIn(b"101 Switching Protocols", response)
            leftover = response.split(b"\r\n\r\n", 1)[1]
            frame = leftover or client.recv(16)
            self.assertEqual(frame, b"\x81\x05hello")
            client.close()
            thread.join(timeout=2)
            self.assertTrue(received)
            self.assertIn(b"GET /dashboard/scorecard/ws HTTP/1.1", received[0])
        finally:
            dashboard.shutdown()
            dashboard.server_close()
            upstream.close()


if __name__ == "__main__":
    unittest.main()
