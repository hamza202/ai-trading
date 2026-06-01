"""feature-contract gate for the daily-anchored VWAP features: causal (freeze test) and
registered. Status pending until the research-loop ablation rules on them."""

from __future__ import annotations

import numpy as np

from backend.features.build import build_features
from backend.features.registry import feature_columns
from backend.features.vwap import _VWAP_COLS

from tests.conftest import make_canonical_bars


def test_vwap_registered():
    assert set(_VWAP_COLS) <= set(feature_columns())


def test_vwap_freeze_no_repaint():
    """VWAP at a past bar must not change when future bars arrive (daily-anchored cumsum
    uses only same-day bars <= t)."""
    full = make_canonical_bars(n=900, minutes=15, seed=31)
    cutoff = 600
    f_full = build_features(full, timeframe="15m")
    f_tr = build_features(full.iloc[:cutoff].reset_index(drop=True), timeframe="15m")
    for col in _VWAP_COLS:
        a = f_full[col].to_numpy(float)[:cutoff]
        b = f_tr[col].to_numpy(float)[:cutoff]
        mask = ~(np.isnan(a) & np.isnan(b))
        assert np.allclose(a[mask], b[mask], equal_nan=True), f"{col} repaints under future bars"
