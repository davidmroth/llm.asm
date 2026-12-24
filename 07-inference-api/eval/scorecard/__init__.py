"""Extensible live scorecard events, sinks, and snapshots."""

from .board import apply_event, empty_snapshot, format_suite_name
from .catalog import enrich_snapshot, suite_title, test_description, test_title
from .event import ScoreEvent, ScorecardError, parse_event
from .sink import FanoutSink, FileSink, HttpSink, MemorySink, ScoreSink, default_sink

__all__ = [
    "FanoutSink",
    "FileSink",
    "HttpSink",
    "MemorySink",
    "ScoreEvent",
    "ScoreSink",
    "ScorecardError",
    "apply_event",
    "default_sink",
    "empty_snapshot",
    "enrich_snapshot",
    "format_suite_name",
    "parse_event",
    "suite_title",
    "test_description",
    "test_title",
]
