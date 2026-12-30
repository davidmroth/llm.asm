"""Load copied dashboard files from disk."""

from __future__ import annotations

from pathlib import Path


class AssetStore:
    def __init__(self, asset_dir: Path) -> None:
        self._asset_dir = asset_dir.resolve()

    def read(self, asset_name: str) -> bytes:
        path = (self._asset_dir / asset_name).resolve()
        if not path.is_relative_to(self._asset_dir):
            raise FileNotFoundError(asset_name)
        return path.read_bytes()
