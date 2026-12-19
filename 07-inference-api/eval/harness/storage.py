"""Restart-safe run storage with unique run IDs, fsynced JSONL, and cleanup."""

from __future__ import annotations

import json
import os
import secrets
import shutil
import tempfile
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

from .models import Outcome, Scorecard, TrialRecord


def generate_run_id(prefix: str = "run") -> str:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return f"{prefix}-{stamp}-{secrets.token_hex(4)}"


class RunStore:
    def __init__(self, out_root: Path, run_id: str | None = None) -> None:
        self.out_root = out_root
        self.run_id = run_id or generate_run_id()
        self.run_dir = out_root / self.run_id
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.trials_path = self.run_dir / "trials.jsonl"
        self.meta_path = self.run_dir / "meta.json"
        self.outcome_path = self.run_dir / "outcome.json"
        self.scorecard_json_path = self.run_dir / "scorecard.json"
        self.scorecard_md_path = self.run_dir / "scorecard.md"

    def write_meta(self, meta: dict[str, Any]) -> None:
        _atomic_write_json(self.meta_path, {"run_id": self.run_id, **meta})

    def append_trial(self, trial: TrialRecord) -> None:
        line = json.dumps(trial.to_dict(), sort_keys=True) + "\n"
        fd = os.open(str(self.trials_path), os.O_CREAT | os.O_APPEND | os.O_WRONLY, 0o600)
        try:
            os.write(fd, line.encode("utf-8"))
            os.fsync(fd)
        finally:
            os.close(fd)

    def load_trials(self) -> list[TrialRecord]:
        if not self.trials_path.is_file():
            return []
        trials: list[TrialRecord] = []
        for raw_line in self.trials_path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line:
                continue
            try:
                trials.append(TrialRecord.from_dict(json.loads(line)))
            except (json.JSONDecodeError, KeyError, ValueError):
                # Ignore a single truncated tail record left by an abrupt kill.
                continue
        return trials

    def completed_keys(self) -> set[tuple[str, str, int]]:
        return {(t.task_id, t.regime, t.seed) for t in self.load_trials()}

    def write_scorecard(self, scorecard: Scorecard, markdown: str) -> None:
        _atomic_write_json(self.scorecard_json_path, scorecard.to_dict())
        _atomic_write_text(self.scorecard_md_path, markdown)

    def write_outcome(self, outcome: Outcome, summary: str, details: dict[str, Any] | None = None) -> None:
        payload = {
            "run_id": self.run_id,
            "outcome": outcome.value,
            "summary": summary,
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "details": details or {},
        }
        _atomic_write_json(self.outcome_path, payload)

    @contextmanager
    def disposable_workspace(self, prefix: str = "asm-eval-ws-") -> Iterator[Path]:
        tmp = Path(tempfile.mkdtemp(prefix=prefix))
        try:
            yield tmp
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


def _atomic_write_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".tmp-", dir=str(path.parent))
    try:
        os.write(fd, content.encode("utf-8"))
        os.fsync(fd)
        os.close(fd)
        os.chmod(tmp_name, 0o600)
        os.replace(tmp_name, str(path))
    except Exception:
        try:
            os.close(fd)
        except OSError:
            pass
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    _atomic_write_text(path, json.dumps(payload, indent=2, sort_keys=True) + "\n")
