import numpy as np
import pandas as pd

from backend.labeling.triple_barrier import BarrierConfig, triple_barrier_labels


def _bars(ohlc: list[tuple[float, float, float, float]]) -> pd.DataFrame:
    """Build a canonical frame from (open, high, low, close) rows."""
    n = len(ohlc)
    times = pd.date_range("2024-01-01", periods=n, freq="1h", tz="UTC")
    o, h, lo, c = zip(*ohlc, strict=True)
    return pd.DataFrame(
        {
            "time_utc": times,
            "open": o,
            "high": h,
            "low": lo,
            "close": c,
            "tick_volume": np.full(n, 100),
            "spread_points": np.full(n, 20),
            "real_volume": np.zeros(n, dtype=int),
        }
    )


def _const_atr(n: int, value: float) -> pd.Series:
    return pd.Series(np.full(n, value, dtype=float))


def test_tp_hit_long():
    bars = _bars([(100, 100, 100, 100), (101, 103, 100, 102), (102, 102, 101, 101)])
    cfg = BarrierConfig(tp_atr_mult=2.0, sl_atr_mult=1.0, max_hold_bars=5)
    out = triple_barrier_labels(
        bars, np.array([0]), np.array([1]), cfg, atr_series=_const_atr(len(bars), 1.0)
    )
    row = out.iloc[0]
    assert row["outcome"] == "tp"
    assert row["label"] == 1
    assert row["meta_label"] == 1
    assert row["exit_price"] == 102.0  # filled at tp level
    assert row["realized_R"] == 2.0
    assert row["confirmed_at"] == bars["time_utc"].iloc[1]  # not back-dated to entry


def test_sl_hit_long():
    bars = _bars([(100, 100, 100, 100), (100, 100.5, 98, 99), (99, 99, 98, 98)])
    cfg = BarrierConfig(tp_atr_mult=2.0, sl_atr_mult=1.0, max_hold_bars=5)
    out = triple_barrier_labels(
        bars, np.array([0]), np.array([1]), cfg, atr_series=_const_atr(len(bars), 1.0)
    )
    row = out.iloc[0]
    assert row["outcome"] == "sl"
    assert row["label"] == -1
    assert row["realized_R"] == -1.0


def test_vertical_neutral():
    rows = [(100, 100, 100, 100)] + [(100, 101, 99.5, 100.2)] * 4
    bars = _bars(rows)
    cfg = BarrierConfig(tp_atr_mult=2.0, sl_atr_mult=1.0, max_hold_bars=3)
    out = triple_barrier_labels(
        bars, np.array([0]), np.array([1]), cfg, atr_series=_const_atr(len(bars), 1.0)
    )
    row = out.iloc[0]
    assert row["outcome"] == "vertical"
    assert row["label"] == 0


def test_short_tp():
    bars = _bars([(100, 100, 100, 100), (99, 100, 97, 98), (98, 98, 97, 97)])
    cfg = BarrierConfig(tp_atr_mult=2.0, sl_atr_mult=1.0, max_hold_bars=5)
    out = triple_barrier_labels(
        bars, np.array([0]), np.array([-1]), cfg, atr_series=_const_atr(len(bars), 1.0)
    )
    row = out.iloc[0]
    assert row["outcome"] == "tp"  # short tp = price falls to 98
    assert row["exit_price"] == 98.0
    assert row["realized_R"] == 2.0


def test_intrabar_tie_is_conservative():
    # Bar touches BOTH tp(102) and sl(99); sl_first must pick the loss.
    bars = _bars([(100, 100, 100, 100), (100, 103, 98, 101)])
    cfg = BarrierConfig(tp_atr_mult=2.0, sl_atr_mult=1.0, max_hold_bars=5, intrabar="sl_first")
    out = triple_barrier_labels(
        bars, np.array([0]), np.array([1]), cfg, atr_series=_const_atr(len(bars), 1.0)
    )
    assert out.iloc[0]["outcome"] == "sl"

    cfg2 = BarrierConfig(tp_atr_mult=2.0, sl_atr_mult=1.0, max_hold_bars=5, intrabar="tp_first")
    out2 = triple_barrier_labels(
        bars, np.array([0]), np.array([1]), cfg2, atr_series=_const_atr(len(bars), 1.0)
    )
    assert out2.iloc[0]["outcome"] == "tp"


def test_freeze_no_repaint():
    """A resolved label must NOT change when future bars are appended."""
    full = _bars(
        [(100, 100, 100, 100), (101, 103, 100, 102)]  # tp hit at idx 1
        + [(102, 110, 90, 95)] * 10  # wild future bars after resolution
    )
    cfg = BarrierConfig(tp_atr_mult=2.0, sl_atr_mult=1.0, max_hold_bars=8)
    atr_full = _const_atr(len(full), 1.0)

    out_full = triple_barrier_labels(full, np.array([0]), np.array([1]), cfg, atr_series=atr_full)
    # truncate to just after resolution (idx 1)
    trunc = full.iloc[:2].reset_index(drop=True)
    out_trunc = triple_barrier_labels(
        trunc, np.array([0]), np.array([1]), cfg, atr_series=atr_full.iloc[:2].reset_index(drop=True)
    )
    for col in ("outcome", "label", "exit_price", "exit_idx", "tp_level", "sl_level"):
        assert out_full.iloc[0][col] == out_trunc.iloc[0][col], f"{col} repainted"
