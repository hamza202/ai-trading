"""Persist emitted signals and their realized outcomes (audit + self-improvement).

Append-only JSONL keyed by the signal's no_repaint_hash, so a signal is never
silently mutated — outcomes are recorded as separate linked records.
"""

from __future__ import annotations

import json
from pathlib import Path

from backend.engine.models import Signal


class SignalStore:
    def __init__(self, root: str | Path = "storage"):
        self.dir = Path(root) / "signals"
        self.dir.mkdir(parents=True, exist_ok=True)
        self.signals_path = self.dir / "emitted.jsonl"
        self.outcomes_path = self.dir / "outcomes.jsonl"

    def append_signal(self, sig: Signal) -> None:
        with self.signals_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(sig.model_dump(), default=str) + "\n")

    def read_signals(self, limit: int | None = None) -> list[dict]:
        if not self.signals_path.exists():
            return []
        with self.signals_path.open("r", encoding="utf-8") as fh:
            rows = [json.loads(line) for line in fh if line.strip()]
        return rows[-limit:] if limit else rows

    def append_outcome(self, no_repaint_hash: str, outcome: dict) -> None:
        rec = {"no_repaint_hash": no_repaint_hash, **outcome}
        with self.outcomes_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec, default=str) + "\n")

    def read_outcomes(self) -> list[dict]:
        if not self.outcomes_path.exists():
            return []
        with self.outcomes_path.open("r", encoding="utf-8") as fh:
            return [json.loads(line) for line in fh if line.strip()]
