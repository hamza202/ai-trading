"""Leakage-audit gate for the event filters: they must be CAUSAL. The freeze test is
definitive — a past event's keep/drop decision must not change when future bars arrive."""

from __future__ import annotations

import numpy as np

from backend.features.build import build_features
from backend.labeling.primary import primary_events
from backend.research.event_filters import make_event_filter

from tests.conftest import make_canonical_bars


def test_no_filter_returns_none():
    assert make_event_filter() is None


def test_filter_only_keeps_matching_session():
    bars = make_canonical_bars(n=400, minutes=60, seed=5)
    feats = build_features(bars, timeframe="1h")
    ev = primary_events(bars, feats, "breakout")
    filt = make_event_filter(session_gate="london_overlap")
    kept = filt(ev, bars, feats)
    assert len(kept) <= len(ev)
    # every kept event must satisfy the condition at its OWN entry bar
    idx = kept["entry_idx"].to_numpy(int)
    ok = (feats["session_london"].to_numpy(float)[idx] > 0) | (feats["session_overlap"].to_numpy(float)[idx] > 0)
    assert ok.all()


def test_htf_align_matches_side():
    bars = make_canonical_bars(n=600, minutes=60, seed=9)
    feats = build_features(bars, timeframe="1h")
    ev = primary_events(bars, feats, "breakout")
    filt = make_event_filter(require_htf_align=True)
    kept = filt(ev, bars, feats)
    idx = kept["entry_idx"].to_numpy(int)
    aligned = np.sign(feats["htf_trend_dir"].to_numpy(float)[idx]) == np.sign(kept["side"].to_numpy(int))
    assert aligned.all()


def test_freeze_no_repaint_under_future_bars():
    """Compute events+filter on the full series and on a truncated prefix; the keep/drop
    decision for events well before the cutoff must be identical (no look-ahead)."""
    full = make_canonical_bars(n=800, minutes=60, seed=13)
    cutoff = 500
    margin = 60  # ignore events within the warmup/lag band just before the cutoff
    filt = make_event_filter(regime_gate="exclude_high_vol", session_gate="london_overlap",
                             require_htf_align=True, max_atr_z=3.0)

    feats_full = build_features(full, timeframe="1h")
    ev_full = primary_events(full, feats_full, "breakout")
    kept_full = filt(ev_full, full, feats_full)
    early_full = set(int(i) for i in kept_full["entry_idx"] if i < cutoff - margin)

    trunc = full.iloc[:cutoff].reset_index(drop=True)
    feats_tr = build_features(trunc, timeframe="1h")
    ev_tr = primary_events(trunc, feats_tr, "breakout")
    kept_tr = filt(ev_tr, trunc, feats_tr)
    early_tr = set(int(i) for i in kept_tr["entry_idx"] if i < cutoff - margin)

    assert early_full == early_tr, "event filter repaints: future bars changed a past decision"


# --- Round-19 LLM-loss-review filters (T1/T2/T3) ------------------------------- #

def test_block_rsi_extreme_drops_chase_entries():
    bars = make_canonical_bars(n=700, minutes=60, seed=21)
    feats = build_features(bars, timeframe="1h")
    ev = primary_events(bars, feats, "breakout")
    kept = make_event_filter(block_rsi_extreme=True)(ev, bars, feats)
    idx = kept["entry_idx"].to_numpy(int); side = kept["side"].to_numpy(int)
    rsi = feats["mom_rsi"].to_numpy(float)[idx]
    assert not (((side > 0) & (rsi >= 70)).any()), "kept a LONG at overbought RSI"
    assert not (((side < 0) & (rsi <= 30)).any()), "kept a SHORT at oversold RSI"


def test_max_preentry_move_drops_chased_moves():
    from backend.utils.indicators import atr
    bars = make_canonical_bars(n=700, minutes=60, seed=22)
    feats = build_features(bars, timeframe="1h")
    ev = primary_events(bars, feats, "breakout")
    thr, N = 1.5, 10
    kept = make_event_filter(max_preentry_move_atr=thr)(ev, bars, feats)
    idx = kept["entry_idx"].to_numpy(int); side = kept["side"].to_numpy(int)
    close = bars["close"].to_numpy(float); av = atr(bars, 14).to_numpy(float)
    for ei, sd in zip(idx, side):
        if ei >= N and np.isfinite(av[ei]) and av[ei] > 0:
            pre = (close[ei] - close[ei - N]) * sd / av[ei]
            assert pre <= thr + 1e-9, f"kept an over-extended entry preentry={pre:.2f}>{thr}"


def test_block_dead_range_drops_range_lowvol():
    bars = make_canonical_bars(n=700, minutes=60, seed=23)
    feats = build_features(bars, timeframe="1h")
    ev = primary_events(bars, feats, "breakout")
    kept = make_event_filter(block_dead_range=True)(ev, bars, feats)
    idx = kept["entry_idx"].to_numpy(int)
    rc = feats["regime_code"].to_numpy(float)[idx]
    z = feats["regime_atr_z"].to_numpy(float)[idx]
    assert not (((rc == 0) & (z < 0)).any()), "kept a dead-range (range & low-vol) entry"


def test_freeze_round19_filters_no_repaint():
    full = make_canonical_bars(n=900, minutes=60, seed=31)
    cutoff, margin = 560, 60
    filt = make_event_filter(block_rsi_extreme=True, max_preentry_move_atr=2.0, block_dead_range=True)
    feats_full = build_features(full, timeframe="1h")
    ev_full = primary_events(full, feats_full, "breakout")
    early_full = set(int(i) for i in filt(ev_full, full, feats_full)["entry_idx"] if i < cutoff - margin)
    trunc = full.iloc[:cutoff].reset_index(drop=True)
    feats_tr = build_features(trunc, timeframe="1h")
    ev_tr = primary_events(trunc, feats_tr, "breakout")
    early_tr = set(int(i) for i in filt(ev_tr, trunc, feats_tr)["entry_idx"] if i < cutoff - margin)
    assert early_full == early_tr, "round-19 filter repaints: future bars changed a past decision"


def test_event_gate_avoid_and_only():
    # A1 event-timing gate reads macro_in_window (1 inside a high-impact window, else 0).
    n = 20
    feats = build_features(make_canonical_bars(n=n, minutes=60), timeframe="1h")
    feats = feats.copy()
    feats["macro_in_window"] = [1.0 if i % 4 == 0 else 0.0 for i in range(len(feats))]
    ev = __import__("pandas").DataFrame({"entry_idx": list(range(len(feats))), "side": [1] * len(feats)})
    bars = make_canonical_bars(n=len(feats), minutes=60)
    avoid = make_event_filter(event_gate="avoid")(ev, bars, feats)
    only = make_event_filter(event_gate="only")(ev, bars, feats)
    assert set(avoid["entry_idx"]) == {i for i in range(len(feats)) if i % 4 != 0}
    assert set(only["entry_idx"]) == {i for i in range(len(feats)) if i % 4 == 0}
