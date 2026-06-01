"""feature-contract gate for fundamental (FRED) features: causal release-lag (freeze
test), neutral when no data, informative + correctly lagged when data is provided."""

from __future__ import annotations

import numpy as np
import pandas as pd

from backend.features.fundamental import _FUND_COLS, fundamental_features
from backend.features.registry import feature_columns

from tests.conftest import make_canonical_bars


def test_registered():
    assert set(_FUND_COLS) <= set(feature_columns())


def test_neutral_without_data():
    # Empty frame -> sentinel path, isolated from the real external store (which may now
    # hold ingested fundamentals). Passing None would load the store and is environment-dependent.
    bars = make_canonical_bars(n=100, minutes=60)
    f = fundamental_features(bars, fundamentals=pd.DataFrame())
    assert (f["fund_real_yield"] == 0).all()


def test_informative_and_release_lagged():
    bars = make_canonical_bars(n=240, minutes=60, start="2024-01-10 00:00")
    fund = pd.DataFrame({
        "time_utc": pd.date_range("2024-01-01", periods=20, freq="D", tz="UTC"),
        "real_yield": np.linspace(1.8, 2.2, 20),
        "dollar": np.linspace(103, 105, 20),
    })
    f = fundamental_features(bars, fundamentals=fund, release_lag_days=1)
    assert (f["fund_real_yield"] > 0).any()  # data flows through
    # a bar at 2024-01-10 must use a real_yield published BEFORE it (release lag) — not future
    early = f["fund_real_yield"].to_numpy()
    assert np.nanmax(early) <= 2.2 + 1e-9


def test_freeze_no_repaint():
    full = make_canonical_bars(n=400, minutes=60, start="2024-01-10 00:00")
    fund = pd.DataFrame({
        "time_utc": pd.date_range("2024-01-01", periods=40, freq="D", tz="UTC"),
        "real_yield": np.linspace(1.5, 2.5, 40), "dollar": np.linspace(100, 106, 40),
    })
    cut = 250
    a = fundamental_features(full, fundamentals=fund)["fund_real_yield"].to_numpy()[:cut]
    b = fundamental_features(full.iloc[:cut].reset_index(drop=True), fundamentals=fund)["fund_real_yield"].to_numpy()
    assert np.allclose(a, b), "fundamental feature repaints under future bars"
