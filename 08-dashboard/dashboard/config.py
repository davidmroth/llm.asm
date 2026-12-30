"""Runtime settings for the standalone dashboard."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


DEFAULT_BIND = "127.0.0.1"
DEFAULT_PORT = 8081
DEFAULT_UPSTREAM = "http://127.0.0.1:8080"


@dataclass(frozen=True)
class Settings:
    bind_addr: str
    port: int
    upstream: str
    asset_dir: Path
    api_key: str | None = None

    @property
    def upstream_host(self) -> str:
        return split_upstream(self.upstream)[0]

    @property
    def upstream_port(self) -> int:
        return split_upstream(self.upstream)[1]

    @property
    def upstream_tls(self) -> bool:
        return split_upstream(self.upstream)[2]


def load_settings(
    bind_addr: str | None = None,
    port: int | None = None,
    upstream: str | None = None,
    asset_dir: Path | None = None,
) -> Settings:
    package_root = Path(__file__).resolve().parent.parent
    return Settings(
        bind_addr=bind_addr or os.environ.get("BIND_ADDR", DEFAULT_BIND),
        port=port or _positive_int("PORT", DEFAULT_PORT),
        upstream=(upstream or os.environ.get("UPSTREAM", DEFAULT_UPSTREAM)).rstrip("/"),
        asset_dir=asset_dir or Path(os.environ.get("ASSET_DIR", package_root / "public")),
        api_key=_api_key(),
    )


def split_upstream(upstream: str) -> tuple[str, int, bool]:
    if upstream.startswith("https://"):
        rest = upstream[len("https://") :]
        tls = True
        default_port = 443
    elif upstream.startswith("http://"):
        rest = upstream[len("http://") :]
        tls = False
        default_port = 80
    else:
        raise ValueError("UPSTREAM must start with http:// or https://")
    host_port = rest.split("/", 1)[0]
    if ":" in host_port:
        host, port_text = host_port.rsplit(":", 1)
        return host, int(port_text), tls
    return host_port, default_port, tls


def _api_key() -> str | None:
    raw = os.environ.get("API_KEY")
    if raw:
        return raw
    key_file = os.environ.get("API_KEY_FILE")
    if not key_file:
        return None
    value = Path(key_file).read_text(encoding="utf-8").strip()
    return value or None


def _positive_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if raw is None:
        return default
    value = int(raw)
    if value <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return value
