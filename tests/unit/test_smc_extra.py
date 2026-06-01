"""Tests for backend.features.smc_extra (equal H/L pools + causal fake breakout).

The freeze test is the key no-repaint guard: features computed on a truncated
prefix of the series must equal features computed on the full series, for bars
far enough from the truncation edge. A look-ahead bug breaks it.
"""

from __future__ import annotations

import numpy as np

from backend.features.smc_extra import smc_extra_features
from backend.utils.indicators import atr
from tests.conftest import make_canonical_bars
from tests.unit.test_triple_barrier import _bars, _const_atr


def test_bearish_fake_breakout_and_equal_highs():
    # Build two near-equal swing highs at origins i=4 and i=10 (price ~110),
    # then a bearish fake-breakout bar at t=14 that wicks above the confirmed
    # high but closes back below, on low volume.
    # left=right=3 so origin i confirms at i+3.
    ohlc = [
        (100, 101, 99, 100),   # 0
        (100, 101, 99, 100),   # 1
        (100, 101, 99, 100),   # 2
        (100, 103, 99, 102),   # 3
        (102, 110, 101, 105),  # 4  swing-high origin (110), confirms at 7
        (105, 106, 100, 101),  # 5
        (101, 102, 99, 100),   # 6
        (100, 101, 99, 100),   # 7  -> swing high (i=4) confirmed here
        (100, 101, 99, 100),   # 8
        (100, 103, 99, 102),   # 9
        (102, 110.05, 101, 105),  # 10 second swing-high origin (~110), confirms 13
        (105, 106, 100, 101),  # 11
        (101, 102, 99, 100),   # 12
        (100, 101, 99, 100),   # 13 -> swing high (i=10) confirmed here
        (100, 112, 99, 100),   # 14 wick ABOVE 110.05, closes back below: fake breakout
        (100, 101, 99, 100),   # 15
    ]
    bars = _bars(ohlc)
    # Make bar 14 low-volume vs trailing mean; keep vol_lookback small.
    vol = np.full(len(bars), 1000, dtype=int)
    vol[14] = 10  # far below trailing mean
    bars = bars.assign(tick_volume=vol)

    out = smc_extra_features(
        bars,
        _const_atr(len(bars), 5.0),
        left=3,
        right=3,
        eq_tol_atr=0.1,
        eq_lookback=50,
        vol_lookback=5,
    )

    # Bearish fake breakout at the wick bar.
    assert out["liq_fake_breakout"].iloc[14] == -1

    # After the second equal high is confirmed (t=13), the two most-recent
    # confirmed highs (110 and 110.05) are within 0.1*ATR(=0.5) -> equal highs.
    assert out["smc_equal_highs"].iloc[13] == 1


def test_freeze_no_repaint():
    bars = make_canonical_bars(n=420, seed=5)
    atr_series = atr(bars)

    full = smc_extra_features(bars, atr_series)
    prefix_bars = bars.iloc[:320]
    prefix = smc_extra_features(prefix_bars, atr(prefix_bars))

    a = full.iloc[210:320].to_numpy(float)
    b = prefix.iloc[210:320].to_numpy(float)
    assert np.allclose(a, b, equal_nan=True), "look-ahead detected: prefix != full"


def test_value_sets():
    bars = make_canonical_bars(n=300, seed=11)
    out = smc_extra_features(bars, atr(bars))

    assert set(out.columns) == {"smc_equal_highs", "smc_equal_lows", "liq_fake_breakout"}
    assert set(np.unique(out["smc_equal_highs"].to_numpy())) <= {0, 1}
    assert set(np.unique(out["smc_equal_lows"].to_numpy())) <= {0, 1}
    assert set(np.unique(out["liq_fake_breakout"].to_numpy())) <= {-1, 0, 1}
