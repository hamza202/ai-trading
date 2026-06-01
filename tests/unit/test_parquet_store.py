import pandas as pd

from backend.data.parquet_store import ParquetStore
from tests.conftest import make_canonical_bars


def test_write_read_roundtrip_preserves_utc(tmp_path):
    store = ParquetStore(tmp_path)
    b = make_canonical_bars(n=30)
    store.write("XAUUSD.s", "1h", b)
    out = store.read("XAUUSD.s", "1h")
    assert len(out) == 30
    assert out["time_utc"].dt.tz is not None
    assert out["time_utc"].iloc[0] == b["time_utc"].iloc[0]


def test_merge_is_idempotent(tmp_path):
    store = ParquetStore(tmp_path)
    b = make_canonical_bars(n=30)
    store.merge("XAUUSD.s", "1h", b)
    store.merge("XAUUSD.s", "1h", b)  # same bars again
    out = store.read("XAUUSD.s", "1h")
    assert len(out) == 30  # no duplicates


def test_merge_extends(tmp_path):
    store = ParquetStore(tmp_path)
    full = make_canonical_bars(n=60)
    store.merge("XAUUSD.s", "1h", full.iloc[:40])
    store.merge("XAUUSD.s", "1h", full.iloc[30:])  # overlapping tail
    out = store.read("XAUUSD.s", "1h")
    assert len(out) == 60
    assert out["time_utc"].is_monotonic_increasing


def test_read_range_filter(tmp_path):
    store = ParquetStore(tmp_path)
    b = make_canonical_bars(n=48, start="2024-01-01 00:00", minutes=60)
    store.write("XAUUSD.s", "1h", b)
    start = pd.Timestamp("2024-01-01 10:00", tz="UTC")
    out = store.read("XAUUSD.s", "1h", start=start)
    assert out["time_utc"].min() >= start
