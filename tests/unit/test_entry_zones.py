"""Measured-level strategies (orb/crt/synth2) must emit a causal ENTRY ZONE, not just a
point (Phase 3): anchor_price + entry_zone_low/high, with low <= high and the anchor inside
the zone. The freeze test proves the zone for a past event does not repaint when future bars
are appended. build_training_set must carry the zone columns aligned to the labeled events."""

from __future__ import annotations

import numpy as np
import pandas as pd

from backend.features.build import build_features
from backend.labeling.meta import build_training_set
from backend.labeling.primary import primary_events
from backend.labeling.triple_barrier import BarrierConfig

from tests.conftest import make_canonical_bars

_ZONE = ["anchor_price", "entry_zone_low", "entry_zone_high"]


def _events(kind, n=1500, minutes=15, seed=5):
    bars = make_canonical_bars(n=n, minutes=minutes, seed=seed).reset_index(drop=True)
    feats = build_features(bars, atr_lookback=14, timeframe="15m")
    return bars, feats, primary_events(bars, feats, kind)


def test_orb_crt_synth2_emit_zone_columns():
    for kind in ("orb", "crt", "synth2"):
        _b, _f, ev = _events(kind)
        for c in _ZONE:
            assert c in ev.columns, f"{kind} missing {c}"
        if ev.empty:
            continue
        lo = ev["entry_zone_low"].to_numpy(float)
        hi = ev["entry_zone_high"].to_numpy(float)
        anc = ev["anchor_price"].to_numpy(float)
        assert np.all(lo <= hi + 1e-9), f"{kind}: zone_low > zone_high"
        # the anchor (broken level / value line / swept extreme) sits within its own zone
        assert np.all((anc >= lo - 1e-6) & (anc <= hi + 1e-6)), f"{kind}: anchor outside zone"


def test_zone_is_causal_freeze_test():
    # appending future bars must not change a past event's zone (no repaint).
    for kind in ("orb", "crt", "synth2"):
        full = make_canonical_bars(n=1600, minutes=15, seed=9).reset_index(drop=True)
        cut = 1000
        f_full = build_features(full, atr_lookback=14, timeframe="15m")
        ev_full = primary_events(full, f_full, kind)
        trunc = full.iloc[:cut].reset_index(drop=True)
        f_tr = build_features(trunc, atr_lookback=14, timeframe="15m")
        ev_tr = primary_events(trunc, f_tr, kind)

        a = ev_full[ev_full["entry_idx"] < cut - 60].set_index("entry_idx")[_ZONE]
        b = ev_tr[ev_tr["entry_idx"] < cut - 60].set_index("entry_idx")[_ZONE]
        common = a.index.intersection(b.index)
        if len(common) == 0:
            continue
        assert np.allclose(a.loc[common].to_numpy(float), b.loc[common].to_numpy(float),
                           equal_nan=True), f"{kind}: entry zone repaints under future bars"


def test_build_training_set_carries_zone_columns_for_event_mode():
    bars, feats, ev = _events("crt", n=2000, minutes=15, seed=7)
    ds = build_training_set(bars, feats, ev, BarrierConfig(2.0, 1.0, 24), barrier_mode="event")
    if ds.empty:
        return
    for c in _ZONE:
        assert c in ds.columns, f"build_training_set dropped {c}"


def test_point_entry_strategy_has_no_zone_columns():
    # a non-measured strategy emits no zone columns, and the pipeline stays clean.
    bars, feats, ev = _events("breakout", n=1500, minutes=240)
    assert "entry_zone_low" not in ev.columns
    ds = build_training_set(bars, feats, ev, BarrierConfig(2.0, 1.0, 24), barrier_mode="atr")
    assert "entry_zone_low" not in ds.columns  # absent and safe
