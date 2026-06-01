"""feature-contract gate for the Round-4 context features: causal (freeze test), correct
ranges, and registered. Status is pending until the research-loop ablation rules on them."""

from __future__ import annotations

import numpy as np

from backend.features.build import build_features
from backend.features.context import _CTX_COLS, context_features
from backend.features.registry import feature_columns

from tests.conftest import make_canonical_bars


def test_all_registered():
    cols = set(feature_columns())
    assert set(_CTX_COLS) <= cols, "context features must be in the registry"


def test_ranges_and_identities():
    bars = make_canonical_bars(n=300, minutes=60, seed=4)
    f = context_features(bars, timeframe="1h")
    # cyclical identities
    assert np.allclose(f["ctx_tod_sin"] ** 2 + f["ctx_tod_cos"] ** 2, 1.0)
    assert np.allclose(f["ctx_dow_sin"] ** 2 + f["ctx_dow_cos"] ** 2, 1.0)
    rp = f["ctx_range_pos"].dropna()
    assert (rp >= -1e-9).all() and (rp <= 1 + 1e-9).all()
    assert (f["ctx_dist_round_atr"].dropna() >= 0).all()


def test_freeze_no_repaint():
    """Recompute on a truncated prefix; context values on early bars must be identical."""
    full = make_canonical_bars(n=900, minutes=60, seed=21)
    cutoff = 600
    margin = 70  # past the longest lookback (HTF RSI ~ 60 HTF bars)
    f_full = build_features(full, timeframe="1h")
    f_tr = build_features(full.iloc[:cutoff].reset_index(drop=True), timeframe="1h")
    for col in _CTX_COLS:
        a = f_full[col].to_numpy(float)[: cutoff - margin]
        b = f_tr[col].to_numpy(float)[: cutoff - margin]
        # equal where both defined (NaN warmup compares equal under the mask)
        mask = ~(np.isnan(a) & np.isnan(b))
        assert np.allclose(a[mask], b[mask], equal_nan=True), f"{col} repaints under future bars"
