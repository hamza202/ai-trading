"""feature-contract gate for macro features: causal (freeze test), neutral when no data,
informative when a schedule is provided, and registered."""

from __future__ import annotations

import numpy as np
import pandas as pd

from backend.features.build import build_features
from backend.features.macro import _CAP, _MACRO_COLS, macro_features
from backend.features.registry import feature_columns

from tests.conftest import make_canonical_bars


def test_registered():
    assert set(_MACRO_COLS) <= set(feature_columns())


def test_neutral_sentinels_without_data():
    bars = make_canonical_bars(n=120, minutes=60)
    f = macro_features(bars, events=None)
    assert (f["macro_mins_to_high"] == _CAP).all()
    assert (f["macro_in_window"] == 0).all()


def test_informative_with_schedule():
    bars = make_canonical_bars(n=200, minutes=60, start="2024-01-01 00:00")
    # one high-impact event mid-series
    ev = pd.DataFrame({"time_utc": [pd.Timestamp("2024-01-05 12:00", tz="UTC")], "impact": ["high"]})
    f = macro_features(bars, events=ev, window_min=60)
    assert f["macro_in_window"].sum() > 0  # some bars fall in the +/-60m window
    assert (f["macro_mins_to_high"] < _CAP).any() and (f["macro_mins_since_high"] < _CAP).any()


def test_freeze_no_repaint():
    full = make_canonical_bars(n=400, minutes=60, start="2024-01-01 00:00")
    ev = pd.DataFrame({"time_utc": [pd.Timestamp("2024-01-08 09:00", tz="UTC")], "impact": ["high"]})
    cutoff = 250
    a = macro_features(full, events=ev)["macro_mins_to_high"].to_numpy()[:cutoff]
    b = macro_features(full.iloc[:cutoff].reset_index(drop=True), events=ev)["macro_mins_to_high"].to_numpy()
    assert np.allclose(a, b), "macro feature repaints under future bars"
