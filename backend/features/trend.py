"""Causal trend features: EMA cascade/slope, Supertrend, swing-structure HH/HL, ADX.

Every value at bar ``t`` is computable from bars ``<= t`` only. EMAs use
``adjust=False`` (trailing recursion), the Supertrend band carries forward from the
PRIOR bar only (loop depends on ``t-1``), ADX uses Wilder ``ewm`` smoothing, and the
HH/HL structure read reuses ``find_confirmed_swings`` — a swing is never used before
its ``confirm_idx`` (lag = ``swing_right`` bars). The freeze test guards no-repaint.

ATR normalization uses the externally-supplied ``atr_series``; bars where ATR is
non-finite or <= 0 yield NaN for the normalized columns (never divide by zero).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from backend.features.structure import find_confirmed_swings
from backend.utils.indicators import atr as _atr


def trend_features(
    bars: pd.DataFrame,
    atr_series: pd.Series,
    *,
    ema_fast: int = 20,
    ema_mid: int = 50,
    ema_slow: int = 200,
    slope_lookback: int = 5,
    st_period: int = 10,
    st_mult: float = 3.0,
    adx_period: int = 14,
    swing_left: int = 3,
    swing_right: int = 3,
) -> pd.DataFrame:
    """Per-bar trend features (all causal). See module docstring for the contract."""
    close = bars["close"].astype(float)
    high = bars["high"].astype(float)
    low = bars["low"].astype(float)
    n = len(bars)

    a = atr_series.to_numpy(float)
    safe_a = np.where((a > 0) & np.isfinite(a), a, np.nan)

    # --- trend_ema_cascade ------------------------------------------------------
    # def: +1 if EMA_fast>EMA_mid>EMA_slow, -1 if EMA_fast<EMA_mid<EMA_slow, else 0.
    # lookback: EMA spans (fast/mid/slow). causal: lag 0 (ewm adjust=False, close_<=t).
    # hypothesis: a stacked EMA fan marks an established trend regime where pullback
    #             entries with the trend resolve favorably more often than against it.
    efast = close.ewm(span=ema_fast, adjust=False).mean().to_numpy(float)
    emid = close.ewm(span=ema_mid, adjust=False).mean().to_numpy(float)
    eslow = close.ewm(span=ema_slow, adjust=False).mean().to_numpy(float)

    cascade = np.zeros(n)
    bull = (efast > emid) & (emid > eslow)
    bear = (efast < emid) & (emid < eslow)
    cascade[bull] = 1.0
    cascade[bear] = -1.0

    # --- trend_ema_slope --------------------------------------------------------
    # def: (EMA_mid_t - EMA_mid_{t-slope_lookback}) / ATR_t  (signed, ATR units).
    # lookback: ema_mid span + slope_lookback. causal: lag 0 (shift(+k) = past only).
    # hypothesis: a steeper mid-EMA slope (in ATR units) indicates stronger directional
    #             momentum, raising the odds a trend-following setup runs to target.
    emid_s = pd.Series(emid, index=bars.index)
    ema_slope = (emid - emid_s.shift(slope_lookback).to_numpy(float)) / safe_a

    # --- trend_supertrend_dir / trend_supertrend_dist ---------------------------
    # def(dir): +1 if close above the Supertrend line, -1 if below (carry on no-cross).
    # def(dist): abs(close_t - line_t) / ATR_t  (>=0, ATR units).
    # lookback: st_period (ATR window). causal: lag 0 — band uses ONLY the prior bar's
    #           Supertrend line/dir (loop t depends on t-1); 0 during ATR warmup.
    # hypothesis: Supertrend direction is a clean trailing trend filter; distance proxies
    #             extension — moderate distance favors continuation, extremes mean-revert.
    st_atr = _atr(bars, st_period).to_numpy(float)
    hl2 = ((high + low) / 2.0).to_numpy(float)
    upper_basic = hl2 + st_mult * st_atr
    lower_basic = hl2 - st_mult * st_atr
    c = close.to_numpy(float)

    final_upper = np.full(n, np.nan)
    final_lower = np.full(n, np.nan)
    st_line = np.full(n, np.nan)
    st_dir = np.zeros(n)

    prev_dir = 0
    for t in range(n):
        if not np.isfinite(st_atr[t]):
            # warmup: ATR not available yet -> no Supertrend, neutral direction.
            continue

        ub, lb = upper_basic[t], lower_basic[t]
        if t == 0 or not np.isfinite(final_upper[t - 1]):
            # first bar with a valid band: initialize from basic bands.
            final_upper[t] = ub
            final_lower[t] = lb
            prev_dir = 1 if c[t] >= lb else -1
        else:
            pu, pl = final_upper[t - 1], final_lower[t - 1]
            # carry-forward depends only on t-1 (prior close & prior final bands).
            final_upper[t] = ub if (ub < pu or c[t - 1] > pu) else pu
            final_lower[t] = lb if (lb > pl or c[t - 1] < pl) else pl

        # direction flips only on a close beyond the carried band.
        if prev_dir == 1:
            d = -1 if c[t] < final_lower[t] else 1
        else:
            d = 1 if c[t] > final_upper[t] else -1
        st_dir[t] = d
        st_line[t] = final_lower[t] if d == 1 else final_upper[t]
        prev_dir = d

    st_dist = np.abs(c - st_line) / safe_a

    # --- trend_hh_hl ------------------------------------------------------------
    # def: +1 if the last two CONFIRMED swing highs are rising AND the last two confirmed
    #      swing lows are rising (HH & HL); -1 if both falling (LH & LL); else 0.
    # lookback: swing_left + swing_right window. causal: lag = swing_right bars — a swing
    #           is consumed only at/after its confirm_idx (never the origin bar).
    # hypothesis: classic Dow uptrend (HH+HL) / downtrend (LH+LL) structure persists;
    #             trades aligned with confirmed structure have higher trade-quality.
    h_arr = high.to_numpy(float)
    l_arr = low.to_numpy(float)
    sh, sl = find_confirmed_swings(h_arr, l_arr, swing_left, swing_right)
    sh_sorted = sorted(sh, key=lambda s: s[1])  # by confirm idx
    sl_sorted = sorted(sl, key=lambda s: s[1])

    hh_hl = np.zeros(n)
    ih = il = 0
    prev_high = prev2_high = np.nan
    prev_low = prev2_low = np.nan
    for t in range(n):
        while ih < len(sh_sorted) and sh_sorted[ih][1] <= t:
            prev2_high, prev_high = prev_high, sh_sorted[ih][2]
            ih += 1
        while il < len(sl_sorted) and sl_sorted[il][1] <= t:
            prev2_low, prev_low = prev_low, sl_sorted[il][2]
            il += 1
        if (
            np.isfinite(prev2_high) and np.isfinite(prev_high)
            and np.isfinite(prev2_low) and np.isfinite(prev_low)
        ):
            if prev_high > prev2_high and prev_low > prev2_low:
                hh_hl[t] = 1.0
            elif prev_high < prev2_high and prev_low < prev2_low:
                hh_hl[t] = -1.0

    # --- trend_strength (ADX) ---------------------------------------------------
    # def: Wilder ADX over adx_period, 0-100. +DM/-DM/TR Wilder-smoothed via
    #      ewm(alpha=1/period, adjust=False); DX = 100*|+DI - -DI|/(+DI + -DI);
    #      ADX = Wilder-smoothed DX.
    # lookback: ~adx_period (recursive ewm, effectively trailing). causal: lag 0.
    # hypothesis: high ADX marks a directional (non-choppy) regime where trend setups
    #             are higher quality; low ADX flags range conditions to fade or skip.
    up_move = high.diff()
    down_move = -low.diff()
    plus_dm = np.where((up_move > down_move) & (up_move > 0), up_move, 0.0)
    minus_dm = np.where((down_move > up_move) & (down_move > 0), down_move, 0.0)
    plus_dm = pd.Series(plus_dm, index=bars.index)
    minus_dm = pd.Series(minus_dm, index=bars.index)

    prev_close = close.shift(1)
    tr = pd.concat(
        [(high - low), (high - prev_close).abs(), (low - prev_close).abs()], axis=1
    ).max(axis=1)

    alpha = 1.0 / adx_period
    atr_w = tr.ewm(alpha=alpha, adjust=False).mean()
    plus_di = 100.0 * plus_dm.ewm(alpha=alpha, adjust=False).mean() / atr_w
    minus_di = 100.0 * minus_dm.ewm(alpha=alpha, adjust=False).mean() / atr_w
    di_sum = plus_di + minus_di
    dx = 100.0 * (plus_di - minus_di).abs() / di_sum.replace(0.0, np.nan)
    # DX is mathematically in [0,100]; clip tiny float overshoot to honor the range.
    adx = dx.ewm(alpha=alpha, adjust=False).mean().clip(0.0, 100.0).to_numpy(float)

    return pd.DataFrame(
        {
            "trend_ema_cascade": cascade,
            "trend_ema_slope": ema_slope,
            "trend_supertrend_dir": st_dir,
            "trend_supertrend_dist": st_dist,
            "trend_hh_hl": hh_hl,
            "trend_strength": adx,
        },
        index=bars.index,
    )
