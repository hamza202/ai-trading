"""Shared, strictly-causal volatility indicators.

These are trailing-only (``center=False``) so the value at bar ``t`` uses bars
``<= t`` exclusively — they pass the freeze test. Used for barrier sizing, the
ATR-breakout baseline, and ATR-based slippage. (These are NOT model features; any
feature must additionally pass the `feature-contract` skill.)
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def true_range(bars: pd.DataFrame) -> pd.Series:
    """True Range. TR_t uses high_t, low_t, close_{t-1} — all known at close of t."""
    high = bars["high"].astype(float)
    low = bars["low"].astype(float)
    prev_close = bars["close"].astype(float).shift(1)  # positive shift = past only
    tr = pd.concat(
        [(high - low), (high - prev_close).abs(), (low - prev_close).abs()], axis=1
    ).max(axis=1)
    return tr


def atr(bars: pd.DataFrame, lookback: int = 14) -> pd.Series:
    """Average True Range via a trailing simple moving average of True Range."""
    tr = true_range(bars)
    return tr.rolling(window=lookback, min_periods=lookback).mean()


def realized_vol(bars: pd.DataFrame, lookback: int = 14) -> pd.Series:
    """Trailing realized volatility in PRICE units (std of close-to-close diffs)."""
    diffs = bars["close"].astype(float).diff()  # past-only
    return diffs.rolling(window=lookback, min_periods=lookback).std()


def rolling_high(bars: pd.DataFrame, lookback: int) -> pd.Series:
    """Highest high over the PRIOR ``lookback`` bars (excludes the current bar)."""
    return bars["high"].astype(float).rolling(window=lookback, min_periods=lookback).max().shift(1)


def rolling_low(bars: pd.DataFrame, lookback: int) -> pd.Series:
    """Lowest low over the PRIOR ``lookback`` bars (excludes the current bar)."""
    return bars["low"].astype(float).rolling(window=lookback, min_periods=lookback).min().shift(1)


def to_array(s: pd.Series) -> np.ndarray:
    return s.to_numpy(dtype=float)


# ---------------------------------------------------------------------------
# Heikin Ashi helpers (causal, trailing-only)
# ---------------------------------------------------------------------------


def heikin_ashi(bars: pd.DataFrame) -> pd.DataFrame:
    """Compute Heikin Ashi OHLC from standard bars (causal, no look-ahead).

    HA formulas:
      ha_close[t] = (open + high + low + close)[t] / 4
      ha_open[t]  = (ha_open[t-1] + ha_close[t-1]) / 2   (recursive)
      ha_high[t]  = max(high[t], ha_open[t], ha_close[t])
      ha_low[t]   = min(low[t], ha_open[t], ha_close[t])

    The recursion starts from bar 0 with ha_open[0] = (open[0] + close[0]) / 2.
    All values at bar t depend only on bars <= t — strictly causal.
    """
    o = bars["open"].astype(float).to_numpy()
    h = bars["high"].astype(float).to_numpy()
    lo = bars["low"].astype(float).to_numpy()
    c = bars["close"].astype(float).to_numpy()
    n = len(bars)

    ha_close = (o + h + lo + c) / 4.0
    ha_open = np.empty(n, dtype=float)
    ha_high = np.empty(n, dtype=float)
    ha_low = np.empty(n, dtype=float)

    ha_open[0] = (o[0] + c[0]) / 2.0
    ha_high[0] = max(h[0], ha_open[0], ha_close[0])
    ha_low[0] = min(lo[0], ha_open[0], ha_close[0])

    for t in range(1, n):
        ha_open[t] = (ha_open[t - 1] + ha_close[t - 1]) / 2.0
        ha_high[t] = max(h[t], ha_open[t], ha_close[t])
        ha_low[t] = min(lo[t], ha_open[t], ha_close[t])

    return pd.DataFrame(
        {"ha_open": ha_open, "ha_high": ha_high, "ha_low": ha_low, "ha_close": ha_close},
        index=bars.index,
    )


def ha_atr(bars: pd.DataFrame, lookback: int = 10) -> pd.Series:
    """ATR computed on Heikin Ashi values (causal).

    Uses HA high/low/close for True Range, then a trailing SMA.
    """
    ha = heikin_ashi(bars)
    ha_h = ha["ha_high"].to_numpy()
    ha_lo = ha["ha_low"].to_numpy()
    ha_c = ha["ha_close"].to_numpy()
    n = len(bars)

    tr = np.empty(n, dtype=float)
    tr[0] = ha_h[0] - ha_lo[0]
    for t in range(1, n):
        tr[t] = max(
            ha_h[t] - ha_lo[t],
            abs(ha_h[t] - ha_c[t - 1]),
            abs(ha_lo[t] - ha_c[t - 1]),
        )

    tr_series = pd.Series(tr, index=bars.index)
    return tr_series.rolling(window=lookback, min_periods=lookback).mean()


def ha_atr_bands(
    bars: pd.DataFrame, atr_period: int = 10, multiplier: float = 3.0
) -> pd.DataFrame:
    """SuperTrend-style ATR bands on Heikin Ashi (causal, carry-forward).

    Returns DataFrame with columns:
      - ha_upper: upper band (HA hl2 + mult * HA_ATR), carried forward
      - ha_lower: lower band (HA hl2 - mult * HA_ATR), carried forward
      - ha_band_dir: +1 if price above lower (bullish), -1 if below upper (bearish)
      - ha_band_line: the active band level (lower if bullish, upper if bearish)

    Band carry-forward logic mirrors Supertrend: the band only moves in favor of
    the trend, never against it, ensuring no look-ahead.
    """
    ha = heikin_ashi(bars)
    ha_h = ha["ha_high"].to_numpy()
    ha_lo = ha["ha_low"].to_numpy()
    ha_c = ha["ha_close"].to_numpy()
    n = len(bars)

    tr = np.empty(n, dtype=float)
    tr[0] = ha_h[0] - ha_lo[0]
    for t in range(1, n):
        tr[t] = max(
            ha_h[t] - ha_lo[t],
            abs(ha_h[t] - ha_c[t - 1]),
            abs(ha_lo[t] - ha_c[t - 1]),
        )
    tr_series = pd.Series(tr, index=bars.index)
    atr_vals = tr_series.rolling(window=atr_period, min_periods=atr_period).mean().to_numpy()

    hl2 = (ha_h + ha_lo) / 2.0
    upper_basic = hl2 + multiplier * atr_vals
    lower_basic = hl2 - multiplier * atr_vals

    final_upper = np.full(n, np.nan)
    final_lower = np.full(n, np.nan)
    band_dir = np.zeros(n)
    band_line = np.full(n, np.nan)

    prev_dir = 0
    for t in range(n):
        if not np.isfinite(atr_vals[t]):
            continue

        ub, lb = upper_basic[t], lower_basic[t]
        if t == 0 or not np.isfinite(final_upper[t - 1]):
            final_upper[t] = ub
            final_lower[t] = lb
            prev_dir = 1 if ha_c[t] >= lb else -1
        else:
            pu, pl = final_upper[t - 1], final_lower[t - 1]
            final_upper[t] = ub if (ub < pu or ha_c[t - 1] > pu) else pu
            final_lower[t] = lb if (lb > pl or ha_c[t - 1] < pl) else pl

        if prev_dir == 1:
            d = -1 if ha_c[t] < final_lower[t] else 1
        else:
            d = 1 if ha_c[t] > final_upper[t] else -1

        band_dir[t] = d
        band_line[t] = final_lower[t] if d == 1 else final_upper[t]
        prev_dir = d

    return pd.DataFrame(
        {
            "ha_upper": final_upper,
            "ha_lower": final_lower,
            "ha_band_dir": band_dir,
            "ha_band_line": band_line,
        },
        index=bars.index,
    )


def ha_no_shadow(bars: pd.DataFrame, tolerance: float = 0.001) -> pd.DataFrame:
    """Detect Heikin Ashi candles with no upper or lower shadow (momentum candles).

    A green HA candle with no lower shadow (ha_open == ha_low) signals strong
    bullish momentum. A red HA candle with no upper shadow (ha_open == ha_high)
    signals strong bearish momentum.

    Args:
        bars: Standard OHLC bars.
        tolerance: Fraction of candle range to allow as "no shadow" (default 0.1%).

    Returns DataFrame with:
      - ha_no_lower_shadow: True if green candle with (ha_open - ha_low) < tol * range
      - ha_no_upper_shadow: True if red candle with (ha_high - ha_open) < tol * range
      - ha_momentum_dir: +1 (bullish momentum), -1 (bearish momentum), 0 (neither)
    """
    ha = heikin_ashi(bars)
    ha_o = ha["ha_open"].to_numpy()
    ha_h = ha["ha_high"].to_numpy()
    ha_lo = ha["ha_low"].to_numpy()
    ha_c = ha["ha_close"].to_numpy()
    n = len(bars)

    candle_range = ha_h - ha_lo
    safe_range = np.where(candle_range > 0, candle_range, 1.0)

    is_green = ha_c > ha_o
    is_red = ha_c < ha_o

    lower_wick = ha_o - ha_lo
    upper_wick = ha_h - ha_o

    no_lower = (lower_wick / safe_range) < tolerance
    no_upper = (upper_wick / safe_range) < tolerance

    ha_no_lower_shadow = is_green & no_lower
    ha_no_upper_shadow = is_red & no_upper

    momentum_dir = np.zeros(n, dtype=int)
    momentum_dir[ha_no_lower_shadow] = 1
    momentum_dir[ha_no_upper_shadow] = -1

    return pd.DataFrame(
        {
            "ha_no_lower_shadow": ha_no_lower_shadow,
            "ha_no_upper_shadow": ha_no_upper_shadow,
            "ha_momentum_dir": momentum_dir,
        },
        index=bars.index,
    )
