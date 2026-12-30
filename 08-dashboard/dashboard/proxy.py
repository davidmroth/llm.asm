"""Forward dashboard data requests to the inference API."""

from __future__ import annotations

import http.client
import select
import socket
import ssl
from typing import Iterable
from urllib.parse import urlsplit

from dashboard.config import Settings


HOP_BY_HOP = {
    "connection",
    "keep-alive",
    "proxy-authenticate",
    "proxy-authorization",
    "te",
    "trailers",
    "transfer-encoding",
    "upgrade",
    "proxy-connection",
}


def proxy_http(
    settings: Settings,
    method: str,
    path: str,
    query: str,
    headers: Iterable[tuple[str, str]],
    body: bytes,
) -> tuple[int, list[tuple[str, str]], bytes]:
    target = path if not query else f"{path}?{query}"
    connection = _http_connection(settings)
    try:
        connection.request(method, target, body=body or None, headers=_forward_headers(headers, settings))
        response = connection.getresponse()
        payload = response.read()
        out_headers = [
            (key, value)
            for key, value in response.getheaders()
            if key.lower() not in HOP_BY_HOP and key.lower() != "content-length"
        ]
        return response.status, out_headers, payload
    finally:
        connection.close()


def proxy_websocket(client: socket.socket, settings: Settings, request_bytes: bytes) -> None:
    upstream = _tcp_connection(settings)
    try:
        upstream.sendall(request_bytes)
        _splice(client, upstream)
    finally:
        upstream.close()


def websocket_request_bytes(
    method: str,
    path: str,
    query: str,
    headers: Iterable[tuple[str, str]],
    settings: Settings,
) -> bytes:
    target = path if not query else f"{path}?{query}"
    lines = [f"{method} {target} HTTP/1.1", f"Host: {settings.upstream_host}:{settings.upstream_port}"]
    saw_authorization = False
    for key, value in headers:
        lowered = key.lower()
        if lowered in {"host", "content-length"}:
            continue
        if lowered == "authorization":
            saw_authorization = True
        lines.append(f"{key}: {value}")
    if settings.api_key and not saw_authorization:
        lines.append(f"Authorization: Bearer {settings.api_key}")
    lines.append("")
    lines.append("")
    return "\r\n".join(lines).encode("iso-8859-1")


def _forward_headers(headers: Iterable[tuple[str, str]], settings: Settings) -> dict[str, str]:
    forwarded: dict[str, str] = {}
    for key, value in headers:
        if key.lower() in HOP_BY_HOP or key.lower() == "host":
            continue
        forwarded[key] = value
    forwarded["Host"] = f"{settings.upstream_host}:{settings.upstream_port}"
    if settings.api_key and "Authorization" not in forwarded and "authorization" not in {
        key.lower() for key in forwarded
    }:
        forwarded["Authorization"] = f"Bearer {settings.api_key}"
    return forwarded


def _http_connection(settings: Settings) -> http.client.HTTPConnection:
    if settings.upstream_tls:
        return http.client.HTTPSConnection(settings.upstream_host, settings.upstream_port, timeout=30)
    return http.client.HTTPConnection(settings.upstream_host, settings.upstream_port, timeout=30)


def _tcp_connection(settings: Settings) -> socket.socket:
    sock = socket.create_connection((settings.upstream_host, settings.upstream_port), timeout=30)
    if settings.upstream_tls:
        context = ssl.create_default_context()
        sock = context.wrap_socket(sock, server_hostname=settings.upstream_host)
    sock.settimeout(None)
    return sock


def _splice(left: socket.socket, right: socket.socket) -> None:
    sockets = [left, right]
    while True:
        readable, _, failed = select.select(sockets, [], sockets, 60)
        if failed:
            return
        if not readable:
            continue
        for source in readable:
            destination = right if source is left else left
            chunk = source.recv(65536)
            if not chunk:
                return
            destination.sendall(chunk)


def upstream_origin(settings: Settings) -> str:
    parsed = urlsplit(settings.upstream)
    return f"{parsed.scheme}://{parsed.netloc}"
