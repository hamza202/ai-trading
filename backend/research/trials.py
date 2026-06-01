"""Cumulative, persistent trial accounting — the memory that makes deflation honest.

DSR deflates the best Sharpe by how many configurations were tried; PBO measures how
well the selected-best generalizes. Both are meaningless unless EVERY trial is counted,
across restarts. ``TrialLog`` is the append-only ledger that guarantees this: a config
killed by a cheap Stage-A screen still counts (Sharpe 0), so the bar a later candidate
must clear keeps rising as the search widens. Restarting the loop reloads the count; it
cannot be reset to flatter a result.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from backend.validation.overfitting import sharpe

_TRIALS_FILE = "trials.jsonl"


class TrialLog:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._records: list[dict] = []
        if self.path.exists():
            self._records = [json.loads(ln) for ln in self.path.read_text(encoding="utf-8").splitlines() if ln.strip()]

    @classmethod
    def load(cls, root: str | Path = "storage/research") -> "TrialLog":
        return cls(Path(root) / _TRIALS_FILE)

    # -- counts ------------------------------------------------------------- #
    @property
    def n_trials(self) -> int:
        return len(self._records)

    def has_hash(self, spec_hash: str) -> bool:
        return any(r.get("spec_hash") == spec_hash for r in self._records)

    # -- recording ---------------------------------------------------------- #
    def _append(self, record: dict) -> None:
        self._records.append(record)
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, default=str) + "\n")

    def record_screened(self, spec_hash: str, label: str, round_idx: int, reason: str) -> None:
        """A config killed before walk-forward. Still a trial: Sharpe 0, no returns."""
        self._append({"spec_hash": spec_hash, "label": label, "round": round_idx,
                       "stage": "A", "reason": reason, "sharpe": 0.0, "returns": None})

    def record_walkforward(self, spec_hash: str, label: str, round_idx: int,
                           wf, promoted: bool, reason: str = "") -> None:
        """A config that reached walk-forward. Sharpe from its per-trade net series."""
        series = list(wf.gated_net_series)
        sr = sharpe(np.asarray(series, float)) if len(series) >= 2 else 0.0
        self._append({
            "spec_hash": spec_hash, "label": label, "round": round_idx, "stage": "B",
            "reason": reason, "promoted": bool(promoted), "sharpe": float(sr),
            "pooled_net_mean": float(wf.pooled_net_mean), "n_gated": int(wf.n_gated),
            "returns": series,
        })

    def note_lockbox_rejection(self, spec_hash: str, confirm: dict) -> None:
        self._append({"spec_hash": spec_hash, "stage": "lockbox", "reason": "lockbox-rejected",
                       "sharpe": 0.0, "returns": None, "confirm": confirm})

    # -- diagnostics for the gate ------------------------------------------ #
    def all_sharpes(self) -> np.ndarray:
        """One Sharpe per recorded trial (the population DSR deflates against)."""
        return np.asarray([float(r.get("sharpe", 0.0)) for r in self._records], float)

    def returns_matrix_top_configs(self, top_n: int = 12, n_buckets: int = 20) -> np.ndarray:
        """(n_buckets x N) per-period returns of the top-N configs by Sharpe, for PBO.

        Each config's per-trade net series is compressed into ``n_buckets`` contiguous
        summed buckets so configs with different trade counts share a common period
        axis. Only configs with at least ``n_buckets`` trades qualify.
        """
        qualifying = [r for r in self._records
                      if r.get("returns") and len(r["returns"]) >= n_buckets]
        qualifying.sort(key=lambda r: r.get("sharpe", 0.0), reverse=True)
        cols = []
        for r in qualifying[:top_n]:
            buckets = [float(np.sum(chunk)) for chunk in np.array_split(np.asarray(r["returns"], float), n_buckets)]
            cols.append(buckets)
        if len(cols) < 2:
            return np.empty((n_buckets, 0))
        return np.array(cols, float).T  # shape (n_buckets, N)
