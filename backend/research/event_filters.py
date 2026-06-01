"""Causal event pre-filters — the Round-2 lever.

Round 1 proved the failure mode: we trade too often with a gross per-trade edge (~2-4)
smaller than the round-trip cost (~20), so costs turn it into a net loss. These filters
DROP events that don't meet a regime / session / higher-timeframe-confluence / volatility
condition, so the model trades far less and only where gross edge has a chance to clear
the spread.

CAUSALITY (leakage-audit gate): a filter's keep/drop decision for the event at bar ``t``
reads ONLY causal feature values at bar ``t`` (``feats`` is computed from bars <= t, and
every column used here carries confirm_lag = 0) plus the event's own proposed side. It
never reads bar ``t+1`` or later. The freeze test in tests/unit/test_event_filters.py
proves that appending future bars does not change a past event's keep/drop decision.
"""

from __future__ import annotations

from typing import Callable

import numpy as np
import pandas as pd

from backend.utils.indicators import atr

EventFilter = Callable[[pd.DataFrame, pd.DataFrame, pd.DataFrame], pd.DataFrame]

_REGIME_GATES = {"trending", "ranging", "exclude_high_vol"}
_SESSION_GATES = {"london_overlap", "overlap", "newyork"}
_EVENT_GATES = {"avoid", "only"}  # avoid/only = outside/inside a high-impact macro window

# Defaults for the LLM-loss-review filters (2026-05; see docs/reports/llm-loss-review-5m-confluence_ha.md
# and docs/STRATEGY_CHANGES.md). The LLM's per-trade review of 1,276 losing 5m trades found the
# dominant loss modes were ENTRY problems: entering against momentum at RSI extremes
# (wrong_direction), chasing already-extended moves (late_entry), and trading dead ranges
# (choppiness). These are causal, configurable pre-filters that test those hypotheses.
_RSI_LONG_MAX = 70.0   # T1: reject LONG at/above this RSI (overbought chase)
_RSI_SHORT_MIN = 30.0  # T1: reject SHORT at/below this RSI (oversold chase)
_PREENTRY_LOOKBACK = 10  # T2: bars of pre-entry move to measure (matches "10 candles before")
_PREENTRY_ATR_PERIOD = 14  # T2: ATR period used to normalise the pre-entry move to vol units


def make_event_filter(
    *,
    regime_gate: str | None = None,
    session_gate: str | None = None,
    require_htf_align: bool = False,
    max_atr_z: float | None = None,
    vwap_align: bool = False,
    adx_min: float | None = None,
    ha_confirm: bool = False,
    block_rsi_extreme: bool = False,
    max_preentry_move_atr: float | None = None,
    block_dead_range: bool = False,
    event_gate: str | None = None,
) -> EventFilter | None:
    """Build a causal event filter, or None if no condition is requested.

    - ``regime_gate``: keep only 'trending' (regime_code==1) / 'ranging' (==0) /
      'exclude_high_vol' (!=2) bars.
    - ``session_gate``: keep only the named session window(s).
    - ``require_htf_align``: keep only events whose side matches the last-closed
      higher-timeframe trend direction (confluence).
    - ``max_atr_z``: drop events on abnormally high-volatility (news) bars.
    - ``block_rsi_extreme`` (T1): drop LONGs with RSI>=70 and SHORTs with RSI<=30 — the
      LLM review found these "enter against momentum at an extreme" losses (wrong_direction).
    - ``max_preentry_move_atr`` (T2): drop events where price already moved more than this
      many ATRs IN THE TRADE DIRECTION over the prior 10 bars — chasing a finished move
      (late_entry).
    - ``block_dead_range`` (T3): drop events in a ranging regime AND below-average volatility
      (regime_code==0 & regime_atr_z<0) — dead chop with no clean direction (choppiness).
    """
    if regime_gate is not None and regime_gate not in _REGIME_GATES:
        raise ValueError(f"unknown regime_gate {regime_gate!r}; have {_REGIME_GATES}")
    if session_gate is not None and session_gate not in _SESSION_GATES:
        raise ValueError(f"unknown session_gate {session_gate!r}; have {_SESSION_GATES}")
    if event_gate is not None and event_gate not in _EVENT_GATES:
        raise ValueError(f"unknown event_gate {event_gate!r}; have {_EVENT_GATES}")
    if (regime_gate is None and session_gate is None and not require_htf_align
            and max_atr_z is None and not vwap_align and adx_min is None and not ha_confirm
            and not block_rsi_extreme and max_preentry_move_atr is None and not block_dead_range
            and event_gate is None):
        return None

    def _filter(events: pd.DataFrame, bars: pd.DataFrame, feats: pd.DataFrame) -> pd.DataFrame:
        if events is None or events.empty:
            return events
        idx = events["entry_idx"].to_numpy(int)
        side = events["side"].to_numpy(int)

        def col(name: str) -> np.ndarray:
            # Read the causal feature value AT each event's own entry bar only.
            return feats[name].to_numpy(float)[idx] if name in feats.columns else np.full(len(idx), np.nan)

        keep = np.ones(len(events), dtype=bool)
        if regime_gate is not None:
            rc = col("regime_code")
            if regime_gate == "trending":
                keep &= rc == 1
            elif regime_gate == "ranging":
                keep &= rc == 0
            else:  # exclude_high_vol
                keep &= rc != 2
        if session_gate is not None:
            if session_gate == "london_overlap":
                keep &= (col("session_london") > 0) | (col("session_overlap") > 0)
            elif session_gate == "overlap":
                keep &= col("session_overlap") > 0
            else:  # newyork
                keep &= col("session_newyork") > 0
        if require_htf_align:
            keep &= np.sign(col("htf_trend_dir")) == np.sign(side)
        if max_atr_z is not None:
            z = col("regime_atr_z")
            keep &= np.isfinite(z) & (z <= max_atr_z)
        if block_rsi_extreme:  # T1: don't chase extremes against momentum
            rsi = col("mom_rsi")
            bad = ((side > 0) & np.isfinite(rsi) & (rsi >= _RSI_LONG_MAX)) | \
                  ((side < 0) & np.isfinite(rsi) & (rsi <= _RSI_SHORT_MIN))
            keep &= ~bad
        if max_preentry_move_atr is not None:  # T2: don't chase an already-extended move
            close = bars["close"].to_numpy(float)
            av = atr(bars, _PREENTRY_ATR_PERIOD).to_numpy(float)[idx]
            move = np.full(len(idx), np.nan)
            ok = idx >= _PREENTRY_LOOKBACK
            move[ok] = (close[idx[ok]] - close[idx[ok] - _PREENTRY_LOOKBACK]) * side[ok]
            with np.errstate(invalid="ignore", divide="ignore"):
                preentry_atr = move / av
            # only drop when we can evaluate it (finite); NaN (warmup) is kept, not dropped
            keep &= ~(np.isfinite(preentry_atr) & (preentry_atr > max_preentry_move_atr))
        if block_dead_range:  # T3: skip dead, directionless chop
            rc = col("regime_code")
            z = col("regime_atr_z")
            dead = (rc == 0) & np.isfinite(z) & (z < 0.0)
            keep &= ~dead
        if event_gate is not None:  # A1: macro event-timing window (needs an ingested calendar)
            in_win = col("macro_in_window")  # 1 inside +/- window of a high-impact event, else 0
            if event_gate == "avoid":
                keep &= ~(in_win > 0)   # don't trade through the news spike
            else:  # "only"
                keep &= in_win > 0      # trade ONLY around scheduled events (the volatile window)
        if vwap_align:
            # trade only in the direction of the daily VWAP premium/discount
            keep &= np.sign(col("vwap_dist_atr")) == np.sign(side)
        if adx_min is not None:
            adx = col("trend_strength")
            keep &= np.isfinite(adx) & (adx >= adx_min)
        if ha_confirm:
            # Heikin-Ashi momentum confirmation: the entry bar's HA candle must be a strong
            # no-opposite-shadow candle in the trade direction (addresses bad entries).
            from backend.utils.indicators import ha_no_shadow
            mdir = ha_no_shadow(bars)["ha_momentum_dir"].to_numpy(float)[idx]
            keep &= mdir == side
        return events.iloc[keep].reset_index(drop=True)

    return _filter
