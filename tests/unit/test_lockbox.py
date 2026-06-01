"""The lockbox is the structural defence against the search peeking at its own
out-of-sample confirmation set. These tests assert the invariants that make it
trustworthy: research data never includes the holdout, the split is immutable once
created, and the holdout can be touched only once per candidate."""

from __future__ import annotations

import pandas as pd
import pytest

from backend.data.parquet_store import ParquetStore
from backend.research.lockbox import Lockbox, LockboxError

from tests.conftest import make_canonical_bars

SYMBOL = "TEST"
EMBARGO = pd.Timedelta(days=7)


def _store_with_bars(tmp_path, n=800, minutes=1440, start="2022-01-01") -> ParquetStore:
    store = ParquetStore(tmp_path)
    bars = make_canonical_bars(n=n, minutes=minutes, start=start)
    store.write(SYMBOL, "4h", bars)
    return store


def _make_lockbox(tmp_path, **kw) -> Lockbox:
    store = kw.pop("store", None) or _store_with_bars(tmp_path)
    return Lockbox.load_or_create(
        store, SYMBOL, timeframes=["4h"], holdout_months=6, embargo=EMBARGO,
        root=tmp_path / "research", **kw,
    )


def test_research_bars_never_returns_holdout(tmp_path):
    lb = _make_lockbox(tmp_path)
    df = lb.research_bars("4h")
    assert not df.empty
    # The strongest invariant: nothing at or after the embargoed research end leaks in.
    assert df["time_utc"].max() <= lb.research_end
    assert df["time_utc"].max() < lb.split_ts


def test_split_is_immutable_after_new_data(tmp_path):
    lb1 = _make_lockbox(tmp_path)
    original_split = lb1.split_ts
    # New data arrives (the kind of thing that would slide a recomputed boundary).
    later = make_canonical_bars(n=200, minutes=1440, start="2024-06-01")
    lb1.store.merge(SYMBOL, "4h", later)
    lb2 = Lockbox.load_or_create(
        lb1.store, SYMBOL, timeframes=["4h"], holdout_months=6, embargo=EMBARGO,
        root=tmp_path / "research",
    )
    assert lb2.split_ts == original_split  # loaded from disk, never recomputed


def test_confirm_is_one_shot_per_spec(tmp_path):
    lb = _make_lockbox(tmp_path)
    seen = {}

    def runner(lockbox_bars):
        df = lockbox_bars("4h")
        seen["min_time"] = df["time_utc"].min()
        return {"net_mean": 1.0, "win_rate": 0.6, "n_trades": 100}

    rec = lb.confirm("hash-A", runner)
    assert rec["net_mean"] == 1.0
    # The runner must have seen ONLY the holdout slice (>= split).
    assert seen["min_time"] >= lb.split_ts

    with pytest.raises(LockboxError):
        lb.confirm("hash-A", runner)  # re-rolling the holdout is forbidden

    # A different candidate is allowed; force overrides but is recorded.
    lb.confirm("hash-B", runner)
    forced = lb.confirm("hash-A", runner, force=True)
    assert forced["forced"] is True


def test_confirm_records_to_ledger(tmp_path):
    lb = _make_lockbox(tmp_path)
    lb.confirm("hash-X", lambda lb_bars: {"net_mean": -0.5, "win_rate": 0.4, "n_trades": 50})
    rows = lb.confirmations()
    assert len(rows) == 1 and rows[0]["spec_hash"] == "hash-X"
    assert lb.already_confirmed("hash-X") and not lb.already_confirmed("nope")
