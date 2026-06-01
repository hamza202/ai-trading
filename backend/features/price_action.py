"""Causal candlestick / price-action features.

Every value at bar ``t`` is computed from the close of bar ``t`` and PRIOR bars
only. Multi-bar patterns (engulfing) reference the prior bar via ``shift(1)``;
the consolidation/breakout windows use trailing rolling windows shifted by one
so the current bar is excluded. No negative shifts, no centered windows, no
look-ahead. The freeze test guards this.

ATR is supplied by the caller (``atr_series``) and assumed to be the strictly
trailing ATR from ``backend.utils.indicators.atr``.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from backend.utils.indicators import rolling_high, rolling_low


def price_action_features(
    bars: pd.DataFrame,
    atr_series: pd.Series,
    *,
    pin_wick_mult: float = 2.0,
    box_lookback: int = 10,
    box_atr_thresh: float = 1.5,
    breakout_body_frac: float = 0.5,
) -> pd.DataFrame:
    """Per-bar candlestick / price-action features (all causal).

    Returns a DataFrame indexed by ``bars.index`` with EXACTLY these columns:

    pa_pin_bar
        Definition: single-bar rejection wick. +1 = bullish pin (long lower
        wick): ``lower_wick > pin_wick_mult*body AND lower_wick > upper_wick``;
        -1 = bearish pin (long upper wick): ``upper_wick > pin_wick_mult*body
        AND upper_wick > lower_wick``; else 0.
        Thresholds: ``pin_wick_mult`` (default 2.0).
        Lookback: 1 bar (current). Causal lag: 0.
        Hypothesis: a long rejection wick marks failed price discovery / a
        liquidity sweep and precedes a reversal in the wick's direction.

    pa_engulfing
        Definition: two-bar engulfing. +1 = bullish engulfing (current
        ``close>open``, prior ``close<open``, current body engulfs prior body:
        ``close>=prior_open AND open<=prior_close``); -1 = bearish engulfing
        (mirror: current ``close<open``, prior ``close>open``,
        ``close<=prior_open AND open>=prior_close``); else 0.
        Prior bar via ``shift(1)`` (causal).
        Lookback: 2 bars. Causal lag: 0.
        Hypothesis: a body that fully reverses and overtakes the prior body
        signals momentum transfer to the engulfing side.

    pa_body_ratio
        Definition: ``body / rng`` in [0, 1]; NaN when ``rng == 0`` (doji /
        zero-range bar — ratio undefined).
        Lookback: 1 bar. Causal lag: 0.
        Hypothesis: high body fraction = decisive (conviction) bar; low body
        fraction = indecision.

    pa_compression
        Definition: 1 if the consolidation box over the PRIOR ``box_lookback``
        bars is tight relative to ATR:
        ``(rolling_max(high) - rolling_min(low)) / atr_t < box_atr_thresh``,
        else 0. The high/low rolling max/min use ``min_periods=box_lookback``
        and ``.shift(1)`` so the current bar is excluded. NaN-guard on ATR: if
        ATR is <=0/NaN or the box is undefined (warm-up), result is 0.
        Thresholds: ``box_atr_thresh`` (default 1.5), ``box_lookback`` (10).
        Lookback: ``box_lookback`` prior bars. Causal lag: 0.
        Hypothesis: volatility compression precedes expansion (breakout).

    pa_breakout_candle
        Definition: +1 if ``close > rolling_high(box_lookback)`` (prior-N high)
        AND ``body/rng >= breakout_body_frac`` AND ``close>open``; -1 mirror
        with ``rolling_low`` and ``close<open``; else 0. ``rolling_high`` /
        ``rolling_low`` already exclude the current bar (shifted).
        Thresholds: ``breakout_body_frac`` (0.5), ``box_lookback`` (10).
        Lookback: ``box_lookback`` prior bars + current. Causal lag: 0.
        Hypothesis: a decisive-bodied close beyond a prior-N extreme confirms a
        range break in that direction.

    Division guards: ``rng == 0`` -> body_ratio NaN, breakout 0 (no break
    asserted on a zero-range bar). ATR <=0/NaN -> compression 0.
    """
    open_ = bars["open"].astype(float)
    high = bars["high"].astype(float)
    low = bars["low"].astype(float)
    close = bars["close"].astype(float)
    a = atr_series.astype(float).to_numpy()

    o = open_.to_numpy()
    h = high.to_numpy()
    lo = low.to_numpy()
    c = close.to_numpy()

    body = np.abs(c - o)
    rng = h - lo
    has_rng = rng > 0
    safe_rng = np.where(has_rng, rng, np.nan)
    upper_wick = h - np.maximum(o, c)
    lower_wick = np.minimum(o, c) - lo

    # --- pa_pin_bar -------------------------------------------------------
    bull_pin = (lower_wick > pin_wick_mult * body) & (lower_wick > upper_wick)
    bear_pin = (upper_wick > pin_wick_mult * body) & (upper_wick > lower_wick)
    pin = np.where(bull_pin, 1.0, np.where(bear_pin, -1.0, 0.0))

    # --- pa_engulfing (prior bar via shift(1), causal) --------------------
    prior_open = open_.shift(1).to_numpy()
    prior_close = close.shift(1).to_numpy()
    prior_known = np.isfinite(prior_open) & np.isfinite(prior_close)
    bull_engulf = (
        prior_known
        & (c > o)
        & (prior_close < prior_open)
        & (c >= prior_open)
        & (o <= prior_close)
    )
    bear_engulf = (
        prior_known
        & (c < o)
        & (prior_close > prior_open)
        & (c <= prior_open)
        & (o >= prior_close)
    )
    engulf = np.where(bull_engulf, 1.0, np.where(bear_engulf, -1.0, 0.0))

    # --- pa_body_ratio ----------------------------------------------------
    body_ratio = body / safe_rng  # NaN where rng == 0
    body_ratio = np.clip(body_ratio, 0.0, 1.0)  # NaN propagates through clip

    # --- pa_compression (prior box, excludes current bar) -----------------
    box_high = high.rolling(box_lookback, min_periods=box_lookback).max().shift(1)
    box_low = low.rolling(box_lookback, min_periods=box_lookback).min().shift(1)
    box_size = (box_high - box_low).to_numpy()
    safe_a = np.where(np.isfinite(a) & (a > 0), a, np.nan)
    box_ratio = box_size / safe_a
    compression = np.where(np.isfinite(box_ratio) & (box_ratio < box_atr_thresh), 1.0, 0.0)

    # --- pa_breakout_candle ----------------------------------------------
    rhigh = rolling_high(bars, box_lookback).to_numpy()  # prior-N high (shifted)
    rlow = rolling_low(bars, box_lookback).to_numpy()  # prior-N low (shifted)
    decisive = body_ratio >= breakout_body_frac  # NaN -> False
    bull_break = np.isfinite(rhigh) & (c > rhigh) & decisive & (c > o)
    bear_break = np.isfinite(rlow) & (c < rlow) & decisive & (c < o)
    breakout = np.where(bull_break, 1.0, np.where(bear_break, -1.0, 0.0))

    return pd.DataFrame(
        {
            "pa_pin_bar": pin,
            "pa_engulfing": engulf,
            "pa_body_ratio": body_ratio,
            "pa_compression": compression,
            "pa_breakout_candle": breakout,
        },
        index=bars.index,
    )
