"""Publish scorecard events to one or more sinks."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Protocol
from urllib.error import URLError
from urllib.request import Request, urlopen

from .board import apply_event, empty_snapshot
from .event import ScoreEvent, stamp_trigger


class ScoreSink(Protocol):
    def publish(self, event: ScoreEvent) -> None:
        """Record one scorecard event."""


class MemorySink:
    def __init__(self) -> None:
        self.events: list[ScoreEvent] = []
        self.snapshot = empty_snapshot()

    def publish(self, event: ScoreEvent) -> None:
        self.events.append(event)
        self.snapshot = apply_event(self.snapshot, event)


class FileSink:
    def __init__(self, directory: Path) -> None:
        self.directory = directory
        self.events_path = directory / "events.jsonl"
        self.snapshot_path = directory / "snapshot.json"
        self.directory.mkdir(parents=True, exist_ok=True)
        self.snapshot = empty_snapshot()
        if self.snapshot_path.is_file():
            self.snapshot = json.loads(self.snapshot_path.read_text(encoding="utf-8"))

    def publish(self, event: ScoreEvent) -> None:
        with self.events_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(event.to_dict(), sort_keys=True) + "\n")
        self.snapshot = apply_event(self.snapshot, event)
        self.snapshot_path.write_text(json.dumps(self.snapshot, indent=2, sort_keys=True) + "\n", encoding="utf-8")


class HttpSink:
    def __init__(self, base_url: str, *, timeout_s: int = 5) -> None:
        self.url = base_url.rstrip("/") + "/dashboard/scorecard/events"
        self.timeout_s = timeout_s

    def publish(self, event: ScoreEvent) -> None:
        request = Request(
            self.url,
            data=json.dumps(event.to_dict()).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urlopen(request, timeout=self.timeout_s) as response:
                response.read()
        except (URLError, OSError, TimeoutError):
            # Live viewing is optional. A missing dashboard must not fail the test.
            return


class FanoutSink:
    def __init__(self, sinks: list[ScoreSink]) -> None:
        self.sinks = sinks

    def publish(self, event: ScoreEvent) -> None:
        stamped = stamp_trigger(event)
        for sink in self.sinks:
            sink.publish(stamped)


def default_sink() -> FanoutSink:
    directory = Path(os.environ.get("ASM_SCORECARD_DIR", "/tmp/asm-scorecard"))
    sinks: list[ScoreSink] = [FileSink(directory)]
    dashboard = os.environ.get("ASM_SCORECARD_URL", "").strip()
    if dashboard:
        sinks.append(HttpSink(dashboard))
    return FanoutSink(sinks)
