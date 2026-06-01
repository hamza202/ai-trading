"""Causal market structure: fractal swings (confirmed with a lag), BOS, CHOCH.

A swing high at origin bar ``i`` needs ``right`` future bars to confirm it is the
local extreme, so it is only KNOWN at bar ``i+right``. Every structure feature here
uses the most-recent swing CONFIRMED as of bar ``t`` — never the origin bar. This
is the no-repaint rule made concrete; the freeze test guards it.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def find_confirmed_swings(
    high: np.ndarray, low: np.ndarray, left: int, right: int
) -> tuple[list[tuple[int, int, float]], list[tuple[int, int, float]]]:
    """Return (swing_highs, swing_lows) as lists of (origin_idx, confirm_idx, price)."""
    n = len(high)
    highs, lows = [], []
    for i in range(left, n - right):
        win_h = high[i - left : i + right + 1]
        win_l = low[i - left : i + right + 1]
        if high[i] == win_h.max():
            highs.append((i, i + right, float(high[i])))
        if low[i] == win_l.min():
            lows.append((i, i + right, float(low[i])))
    return highs, lows


def _step_last_confirmed(n: int, swings: list[tuple[int, int, float]]) -> tuple[np.ndarray, np.ndarray]:
    """Step arrays: price and origin-idx of the most recent swing confirmed by bar t."""
    price = np.full(n, np.nan)
    origin = np.full(n, np.nan)
    swings_sorted = sorted(swings, key=lambda s: s[1])  # by confirm idx
    j = 0
    cur_price, cur_origin = np.nan, np.nan
    for t in range(n):
        while j < len(swings_sorted) and swings_sorted[j][1] <= t:
            cur_origin, _, cur_price = swings_sorted[j][0], swings_sorted[j][1], swings_sorted[j][2]
            j += 1
        price[t] = cur_price
        origin[t] = cur_origin
    return price, origin


def structure_features(
    bars: pd.DataFrame, atr: pd.Series, *, left: int = 3, right: int = 3
) -> pd.DataFrame:
    """Per-bar structure features (all causal)."""
    high = bars["high"].to_numpy(float)
    low = bars["low"].to_numpy(float)
    close = bars["close"].to_numpy(float)
    a = atr.to_numpy(float)
    n = len(bars)

    sh, sl = find_confirmed_swings(high, low, left, right)
    sh_price, _ = _step_last_confirmed(n, sh)
    sl_price, _ = _step_last_confirmed(n, sl)

    safe_a = np.where((a > 0) & np.isfinite(a), a, np.nan)
    dist_high = (sh_price - close) / safe_a   # >0: confirmed swing high above price
    dist_low = (close - sl_price) / safe_a    # >0: confirmed swing low below price

    bos_dir = np.zeros(n)
    bars_since_bos = np.full(n, np.nan)
    choch_flag = np.zeros(n)
    last_dir = 0
    last_bos_bar = np.nan
    for t in range(n):
        d = 0
        if np.isfinite(sh_price[t]) and close[t] > sh_price[t]:
            d = 1
        elif np.isfinite(sl_price[t]) and close[t] < sl_price[t]:
            d = -1
        if d != 0:
            if last_dir != 0 and d != last_dir:
                choch_flag[t] = 1.0  # change of character: break opposite to prior
            last_dir = d
            last_bos_bar = t
        bos_dir[t] = last_dir
        bars_since_bos[t] = (t - last_bos_bar) if np.isfinite(last_bos_bar) else np.nan

    return pd.DataFrame(
        {
            "struct_dist_swing_high": dist_high,
            "struct_dist_swing_low": dist_low,
            "struct_bos_dir": bos_dir,
            "struct_bars_since_bos": bars_since_bos,
            "struct_choch": choch_flag,
        },
        index=bars.index,
    )
