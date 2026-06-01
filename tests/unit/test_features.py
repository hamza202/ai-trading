import numpy as np
import pandas as pd
import pytest

from backend.features.build import build_features, feature_matrix
from backend.features.fractional_diff import frac_diff, frac_diff_weights
from backend.features.registry import feature_columns
from backend.features.smc import smc_features
from backend.features.structure import structure_features
from backend.utils.indicators import atr
from tests.conftest import make_canonical_bars
from tests.unit.test_triple_barrier import _bars


def test_frac_diff_weights_start_at_one():
    w = frac_diff_weights(0.4)
    assert w[-1] == 1.0  # newest weight is 1 (oldest-first ordering)
    assert len(w) > 2


def test_frac_diff_freeze():
    s = pd.Series(np.cumsum(np.random.default_rng(0).normal(size=400)) + 100)
    full = frac_diff(s, d=0.4)
    trunc = frac_diff(s.iloc[:300], d=0.4)
    a, b = full.iloc[150:300].to_numpy(), trunc.iloc[150:300].to_numpy()
    assert np.allclose(a, b, equal_nan=True)


def test_build_features_freeze_no_repaint():
    """Appending future bars must not change any past feature value (the core guard)."""
    bars = make_canonical_bars(n=420, seed=5)
    full = build_features(bars)
    trunc = build_features(bars.iloc[:320])
    cols = feature_columns()
    f_full = full.loc[150:319, cols].to_numpy(float)
    f_trunc = trunc.loc[150:319, cols].to_numpy(float)
    assert np.allclose(f_full, f_trunc, equal_nan=True), "a feature repainted under truncation"


def test_swing_confirmation_lag():
    # A clear swing high at origin idx 3 (high=20); with right=2 it is confirmed at
    # idx 5 and must be UNKNOWN (NaN) at idx 3 and 4, then known from idx 5 onward.
    rows = [(10, 11, 9, 10), (10, 12, 9, 11), (11, 13, 10, 12),
            (12, 20, 11, 19), (19, 18, 12, 13), (13, 14, 11, 12),
            (12, 13, 10, 11), (11, 12, 9, 10)]
    bars = _bars(rows)
    a = atr(bars, 2).bfill().fillna(1.0)
    sh = structure_features(bars, a, left=2, right=2)["struct_dist_swing_high"]
    assert not np.isfinite(sh.iloc[3]), "swing must NOT be known at its origin bar (repaint!)"
    assert not np.isfinite(sh.iloc[4]), "swing must NOT be known before the confirm bar"
    assert np.isfinite(sh.iloc[5]), "swing must be known exactly at confirm bar (origin+right)"

    # Freeze: truncating right after the origin (before confirmation) must keep it NaN.
    trunc = bars.iloc[:5].reset_index(drop=True)
    sh_t = structure_features(trunc, atr(trunc, 2).bfill().fillna(1.0), left=2, right=2)["struct_dist_swing_high"]
    assert not np.isfinite(sh_t.iloc[3]) and not np.isfinite(sh_t.iloc[4])


def test_fvg_detected_as_zone():
    # Bullish FVG at bar 2: low[2]=12.2 > high[0]=11 -> zone (11.0, 12.2), mid=11.6.
    # Use ATR=1 so distance = |close - mid| / 1 = |12.8 - 11.6| = 1.2.
    rows = [(10, 11, 10, 10.5), (10.5, 12, 10.4, 11.8), (12.5, 13, 12.2, 12.8)]
    bars = _bars(rows)
    a = pd.Series(np.ones(len(bars)))
    feats = smc_features(bars, a, max_age=10)
    assert feats["smc_dist_bull_fvg"].iloc[2] == pytest.approx(1.2, abs=1e-6)
    # No bullish FVG is known before its confirming 3rd bar -> sentinel/NaN region.
    assert not np.isfinite(feats["smc_dist_bull_fvg"].iloc[1])


def test_feature_matrix_columns_match_registry():
    bars = make_canonical_bars(n=300)
    feats = build_features(bars)
    X, valid = feature_matrix(feats)
    assert list(X.columns) == feature_columns()
    assert len(valid) > 0
