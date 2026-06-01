from __future__ import annotations

from backend.features.build import build_features
from backend.labeling.primary import primary_events
from tests.conftest import make_canonical_bars


def test_confluence_pullback_emits_zone_columns():
    bars = make_canonical_bars(n=1800, minutes=5, seed=42).reset_index(drop=True)
    feats = build_features(bars, atr_lookback=14, timeframe="5m")
    ev = primary_events(bars, feats, "confluence_ha_pullback")
    expected = {"entry_idx", "side", "anchor_price", "entry_zone_low", "entry_zone_high"}
    assert expected.issubset(set(ev.columns))


def test_confluence_pullback_zone_bounds_ordered():
    bars = make_canonical_bars(n=2200, minutes=5, seed=7).reset_index(drop=True)
    feats = build_features(bars, atr_lookback=14, timeframe="5m")
    ev = primary_events(bars, feats, "confluence_ha_pullback")
    if ev.empty:
        return
    lo = ev["entry_zone_low"].astype(float)
    hi = ev["entry_zone_high"].astype(float)
    assert (lo <= hi).all()
