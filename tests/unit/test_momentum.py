import numpy as np

from backend.features.momentum import momentum_features
from backend.utils.indicators import atr
from tests.conftest import make_canonical_bars
from tests.unit.test_triple_barrier import _bars


def test_rsi_rises_and_macd_positive_on_uptrend():
    # Strong monotonic up-move.
    rows = [(100 + i, 100 + i + 0.5, 100 + i - 0.2, 100 + i + 0.3) for i in range(40)]
    bars = _bars(rows)
    a = atr(bars, lookback=14)
    out = momentum_features(bars, a)

    rsi = out["mom_rsi"].to_numpy(float)
    finite = rsi[np.isfinite(rsi)]
    # On a pure uptrend RSI should pin high.
    assert finite[-1] > 80.0
    # RSI should be rising over the move.
    assert rsi[-1] >= rsi[15]
    # MACD histogram sign positive on a strong uptrend (where finite).
    mh = out["mom_macd_hist"].to_numpy(float)
    assert mh[-1] > 0.0


def test_freeze_no_repaint():
    bars = make_canonical_bars(n=420, seed=5)
    a_full = atr(bars, lookback=14)
    full = momentum_features(bars, a_full)

    sub = bars.iloc[:320].copy()
    a_sub = atr(sub, lookback=14)
    part = momentum_features(sub, a_sub)

    cols = ["mom_rsi", "mom_macd_hist", "mom_stoch_rsi", "mom_rsi_div"]
    f = full[cols].to_numpy(float)[210:319]
    p = part[cols].to_numpy(float)[210:319]
    assert np.allclose(f, p, equal_nan=True)


def test_range_sanity():
    bars = make_canonical_bars(n=300, seed=11)
    a = atr(bars, lookback=14)
    out = momentum_features(bars, a)

    rsi = out["mom_rsi"].to_numpy(float)
    rsi = rsi[np.isfinite(rsi)]
    assert np.all(rsi >= 0.0) and np.all(rsi <= 100.0)

    sr = out["mom_stoch_rsi"].to_numpy(float)
    sr = sr[np.isfinite(sr)]
    assert np.all(sr >= 0.0) and np.all(sr <= 1.0)

    div = out["mom_rsi_div"].to_numpy(float)
    div = div[np.isfinite(div)]
    assert set(np.unique(div)).issubset({-1.0, 0.0, 1.0})
