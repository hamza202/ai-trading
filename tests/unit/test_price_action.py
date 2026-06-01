import numpy as np
import pandas as pd

from backend.features.price_action import price_action_features
from backend.utils.indicators import atr
from tests.conftest import make_canonical_bars
from tests.unit.test_triple_barrier import _bars

_COLS = [
    "pa_pin_bar",
    "pa_engulfing",
    "pa_body_ratio",
    "pa_compression",
    "pa_breakout_candle",
]


def _const_atr(n: int, value: float) -> pd.Series:
    return pd.Series(np.full(n, value, dtype=float))


def test_hand_built_patterns():
    # rows: (open, high, low, close)
    # 0..9: flat consolidation around 100 (box_lookback=10 prior bars)
    # 10: bullish pin bar (tiny body, long lower wick)
    # 11: bearish setup bar (close < open) -> prior bar for engulfing
    # 12: bullish engulfing of bar 11
    # 13: breakout candle: decisive bullish body closing above the prior box high
    rows = [(100.0, 100.2, 99.8, 100.0) for _ in range(10)]
    rows.append((100.0, 100.2, 98.0, 100.1))  # 10: bullish pin
    rows.append((101.0, 101.1, 99.9, 100.0))  # 11: bearish bar (prior for engulf)
    rows.append((99.5, 101.6, 99.4, 101.5))   # 12: bullish engulfing
    rows.append((100.5, 106.0, 100.4, 105.5)) # 13: breakout above prior 10-bar high
    bars = _bars(rows)
    out = price_action_features(bars, _const_atr(len(bars), 1.0))

    assert list(out.columns) == _COLS

    assert out["pa_pin_bar"].iloc[10] == 1
    assert out["pa_engulfing"].iloc[12] == 1
    assert out["pa_breakout_candle"].iloc[13] == 1


def test_freeze_no_repaint():
    bars = make_canonical_bars(n=420, seed=5)
    full = price_action_features(bars, atr(bars))
    sliced = price_action_features(bars.iloc[:320], atr(bars.iloc[:320]))
    a = full.iloc[210:320].to_numpy(float)
    b = sliced.iloc[210:320].to_numpy(float)
    assert np.allclose(a, b, equal_nan=True)


def test_value_domains():
    bars = make_canonical_bars(n=300, seed=11)
    out = price_action_features(bars, atr(bars))

    for col in ("pa_pin_bar", "pa_engulfing", "pa_breakout_candle"):
        assert set(np.unique(out[col].to_numpy())).issubset({-1.0, 0.0, 1.0})

    br = out["pa_body_ratio"].to_numpy(float)
    finite = br[np.isfinite(br)]
    assert np.all(finite >= 0.0) and np.all(finite <= 1.0)

    assert set(np.unique(out["pa_compression"].to_numpy())).issubset({0.0, 1.0})
