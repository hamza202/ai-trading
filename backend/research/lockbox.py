"""Final-holdout discipline for the automated edge-research loop.

An iterative search is, by construction, a multiple-testing machine. The lockbox is
the structural defence: it owns ONE immutable split timestamp. The most-recent slice
(default: the last 18 months) is reserved, and the search physically cannot read it —
the loop reads bars only through :meth:`Lockbox.research_bars`, which slices the store
strictly BEFORE the split minus an embargo (so no research-set label can resolve on a
lockbox bar).

The lockbox slice is touched only by :meth:`Lockbox.confirm` — at most once per
candidate ``spec_hash``, recorded in an append-only ledger — to confirm or reject the
single best candidate that already passed every in-research gate. You therefore cannot
quietly re-roll the holdout against tweaked variants and cherry-pick a winner.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Callable

import pandas as pd

from backend.data.parquet_store import ParquetStore

_LOCKBOX_FILE = "lockbox.json"
_LEDGER_FILE = "lockbox_confirmations.jsonl"
_DEFAULT_EMBARGO = pd.Timedelta(days=7)  # >= 4h * 24-bar max_hold, with margin

# A provider the confirm-runner uses to read holdout bars for one timeframe.
LockboxBarsProvider = Callable[[str], pd.DataFrame]


class LockboxError(RuntimeError):
    """Raised on any attempt to misuse the holdout (re-roll, missing data, etc.)."""


def _to_utc(ts: pd.Timestamp | str) -> pd.Timestamp:
    t = pd.Timestamp(ts)
    return t.tz_localize("UTC") if t.tzinfo is None else t.tz_convert("UTC")


class Lockbox:
    """Owns an immutable research/holdout split for one symbol.

    Use :meth:`load_or_create` rather than the constructor: the split is computed
    once and persisted, then loaded verbatim forever after.
    """

    def __init__(
        self,
        store: ParquetStore,
        symbol: str,
        split_ts: pd.Timestamp,
        embargo: pd.Timedelta,
        root: str | Path,
    ) -> None:
        self.store = store
        self.symbol = symbol
        self.split_ts = _to_utc(split_ts)
        self.embargo = pd.Timedelta(embargo)
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    # -- construction ------------------------------------------------------- #
    @classmethod
    def load_or_create(
        cls,
        store: ParquetStore,
        symbol: str,
        *,
        timeframes: list[str],
        holdout_months: int = 18,
        embargo: pd.Timedelta | str | None = None,
        root: str | Path = "storage/research",
    ) -> "Lockbox":
        root = Path(root)
        root.mkdir(parents=True, exist_ok=True)
        path = root / _LOCKBOX_FILE
        if path.exists():
            data = json.loads(path.read_text(encoding="utf-8"))
            return cls(store, data["symbol"], pd.Timestamp(data["split_ts"]),
                       pd.Timedelta(data["embargo"]), root)

        last_times = []
        for tf in timeframes:
            try:
                df = store.read(symbol, tf)
            except FileNotFoundError:
                continue
            if not df.empty:
                last_times.append(df["time_utc"].max())
        if not last_times:
            raise LockboxError(f"no stored bars for {symbol} in {timeframes}; cannot create lockbox")

        last_time = _to_utc(max(last_times))
        split_ts = _to_utc(last_time - pd.DateOffset(months=holdout_months))
        emb = pd.Timedelta(embargo) if embargo is not None else _DEFAULT_EMBARGO

        data = {
            "symbol": symbol,
            "split_ts": split_ts.isoformat(),
            "embargo": str(emb),
            "holdout_months": holdout_months,
            "timeframes": list(timeframes),
            "last_bar_time": last_time.isoformat(),
            "created_at": pd.Timestamp.now(tz="UTC").isoformat(),
        }
        path.write_text(json.dumps(data, indent=2), encoding="utf-8")
        return cls(store, symbol, split_ts, emb, root)

    # -- research side (search may read this only) -------------------------- #
    @property
    def research_end(self) -> pd.Timestamp:
        """Last timestamp the search is allowed to see: split minus the embargo."""
        return self.split_ts - self.embargo

    def research_bars(self, timeframe: str) -> pd.DataFrame:
        """Bars strictly before the embargoed split — the ONLY data the loop reads.

        ``ParquetStore.read`` filters with ``time_utc <= end``; we pass
        ``research_end`` so the returned frame can never include a holdout bar. The
        assert is a tripwire: if the store contract ever changes, the search fails
        loudly rather than silently leaking the holdout.
        """
        df = self.store.read(self.symbol, timeframe, end=self.research_end)
        if not df.empty:
            assert df["time_utc"].max() <= self.research_end, "lockbox leak: research bars cross the split"
        return df

    # -- holdout side (confirm only) ---------------------------------------- #
    def _lockbox_bars(self, timeframe: str) -> pd.DataFrame:
        """Holdout bars (>= split). Private: reachable only through ``confirm``."""
        return self.store.read(self.symbol, timeframe, start=self.split_ts)

    def confirm(self, spec_hash: str, runner: Callable[[LockboxBarsProvider], dict], *,
                force: bool = False) -> dict:
        """Run a candidate ONCE against the holdout and append the result to the ledger.

        ``runner`` receives a provider that yields holdout bars per timeframe and
        returns a metrics dict (e.g. net_mean, win_rate, n_trades, ...). A given
        ``spec_hash`` may be confirmed only once; a second attempt raises unless
        ``force=True`` (which is recorded, so an override is never silent).
        """
        if not force and self.already_confirmed(spec_hash):
            raise LockboxError(
                f"spec {spec_hash!r} was already confirmed against the holdout; refusing to "
                f"re-roll it (pass force=True to override — this is logged)."
            )
        metrics = runner(self._lockbox_bars)
        record = {
            "spec_hash": spec_hash,
            "forced": bool(force),
            "confirmed_at": pd.Timestamp.now(tz="UTC").isoformat(),
            **metrics,
        }
        with (self.root / _LEDGER_FILE).open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, default=str) + "\n")
        return record

    # -- ledger introspection ----------------------------------------------- #
    def confirmations(self) -> list[dict]:
        path = self.root / _LEDGER_FILE
        if not path.exists():
            return []
        return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]

    def already_confirmed(self, spec_hash: str) -> bool:
        return any(r.get("spec_hash") == spec_hash and not r.get("forced") for r in self.confirmations())
