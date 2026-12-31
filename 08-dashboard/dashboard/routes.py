"""Classify dashboard URLs as local pages, static assets, or API proxies."""

from __future__ import annotations

from dataclasses import dataclass
from urllib.parse import urlsplit


STATIC_FILES = {
    "/dashboard": ("dashboard.html", "text/html; charset=utf-8"),
    "/dashboard/": ("dashboard.html", "text/html; charset=utf-8"),
    "/dashboard/requests": ("dashboard.html", "text/html; charset=utf-8"),
    "/dashboard/model": ("model.html", "text/html; charset=utf-8"),
    "/dashboard/scorecard": ("scorecard.html", "text/html; charset=utf-8"),
    "/dashboard/dashboard.css": ("dashboard.css", "text/css; charset=utf-8"),
    "/dashboard/loading.js": ("loading.js", "text/javascript; charset=utf-8"),
    "/dashboard/nav.css": ("nav.css", "text/css; charset=utf-8"),
    "/dashboard/nav.js": ("nav.js", "text/javascript; charset=utf-8"),
    "/dashboard/scorecard.css": ("scorecard.css", "text/css; charset=utf-8"),
    "/dashboard/scorecard.js": ("scorecard.js", "text/javascript; charset=utf-8"),
    "/dashboard/model/view.js": ("model/view.js", "text/javascript; charset=utf-8"),
    "/dashboard/model/decode-timing.js": ("model/decode-timing.js", "text/javascript; charset=utf-8"),
    "/dashboard/model/tabs.js": ("model/tabs.js", "text/javascript; charset=utf-8"),
    "/dashboard/model/timing-view.js": ("model/timing-view.js", "text/javascript; charset=utf-8"),
    "/dashboard/model/prefill-timing.js": ("model/prefill-timing.js", "text/javascript; charset=utf-8"),
    "/dashboard/model/vision-timing.js": ("model/vision-timing.js", "text/javascript; charset=utf-8"),
    "/dashboard/model/view.css": ("model/view.css", "text/css; charset=utf-8"),
    "/favicon.svg": ("favicon.svg", "image/svg+xml"),
}

PROXY_EXACT = {
    "/dashboard/data",
    "/dashboard/metrics",
    "/dashboard/model/data",
    "/dashboard/expert-cache/data",
    "/dashboard/decode-timing/data",
    "/dashboard/prefill-timing/data",
    "/dashboard/vision-timing/data",
    "/dashboard/scorecard/data",
    "/dashboard/scorecard/runs",
    "/dashboard/scorecard/suites",
    "/dashboard/scorecard/tests",
    "/dashboard/scorecard/launch",
    "/dashboard/scorecard/events",
    "/dashboard/scorecard/ws",
    "/metrics",
    "/health",
    "/ready",
}

PROXY_PREFIXES = ("/dashboard/scorecard/runs/",)

REDIRECTS = {
    "/": "/dashboard",
    "/favicon.ico": "/favicon.svg",
    "/requests": "/dashboard/requests",
    "/model": "/dashboard/model",
    "/model/data": "/dashboard/model/data",
    "/model/view.js": "/dashboard/model/view.js",
    "/model/view.css": "/dashboard/model/view.css",
    "/nav.css": "/dashboard/nav.css",
    "/nav.js": "/dashboard/nav.js",
}


@dataclass(frozen=True)
class Route:
    kind: str
    path: str
    query: str
    asset_name: str | None = None
    content_type: str | None = None
    redirect_to: str | None = None


def classify(raw_path: str) -> Route:
    parsed = urlsplit(raw_path)
    path = parsed.path or "/"
    query = parsed.query
    if path in REDIRECTS:
        target = REDIRECTS[path]
        if query:
            target = f"{target}?{query}"
        return Route("redirect", path, query, redirect_to=target)
    if path in STATIC_FILES:
        asset_name, content_type = STATIC_FILES[path]
        return Route("static", path, query, asset_name=asset_name, content_type=content_type)
    if path in PROXY_EXACT or path.startswith(PROXY_PREFIXES):
        return Route("proxy", path, query)
    return Route("missing", path, query)


def is_websocket_upgrade(headers: dict[str, str]) -> bool:
    upgrade = headers.get("upgrade", "")
    connection = headers.get("connection", "")
    return upgrade.lower() == "websocket" and "upgrade" in connection.lower()
