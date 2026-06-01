"""Smart-money concepts as causal, zone-based features: Fair Value Gaps + order blocks.

These are HYPOTHESES, not gospel (feature-contract). Definitions are explicit and
configurable; zones are stored as (low, high) and confirmed with a lag. Expect some
to fail the ablation — that is the system working.

FVG (3-bar imbalance), confirmed at the 3rd bar i:
  bullish: low[i] > high[i-2]  -> zone (high[i-2], low[i])
  bearish: high[i] < low[i-2]  -> zone (low[i-2], high[i])
A zone is "active" until price trades back through it (filled) or it ages out.

Order block (displacement-based), confirmed at the displacement bar i:
  bullish: net up-move over the prior `disp` bars exceeds k*ATR -> the last DOWN
           candle in that window is the bullish OB zone (its low, high).
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def _zone_features(
    n: int,
    close: np.ndarray,
    high: np.ndarray,
    low: np.ndarray,
    a: np.ndarray,
    zones: list[tuple[int, str, float, float]],  # (confirm_idx, side, zlow, zhigh)
    max_age: int,
):
    """Per-bar: in-zone flag (-1/0/+1) and ATR-distance to nearest active bull/bear zone."""
    in_zone = np.zeros(n)
    dist_bull = np.full(n, np.nan)
    dist_bear = np.full(n, np.nan)
    zones_sorted = sorted(zones, key=lambda z: z[0])
    active: list[tuple[int, str, float, float]] = []
    j = 0
    for t in range(n):
        while j < len(zones_sorted) and zones_sorted[j][0] <= t:
            active.append(zones_sorted[j])
            j += 1
        # prune: aged out or filled (price traded through the zone this bar)
        kept = []
        for (ci, side, zlo, zhi) in active:
            if t - ci > max_age:
                continue
            filled = low[t] <= zlo and high[t] >= zhi
            if not filled:
                kept.append((ci, side, zlo, zhi))
        active = kept

        safe = a[t] if (a[t] > 0 and np.isfinite(a[t])) else np.nan
        bull_d, bear_d, flag = np.nan, np.nan, 0.0
        for (_ci, side, zlo, zhi) in active:
            mid = 0.5 * (zlo + zhi)
            inside = zlo <= close[t] <= zhi
            if side == "bull":
                d = abs(close[t] - mid) / safe if np.isfinite(safe) else np.nan
                bull_d = d if (np.isnan(bull_d) or d < bull_d) else bull_d
                if inside:
                    flag = 1.0
            else:
                d = abs(close[t] - mid) / safe if np.isfinite(safe) else np.nan
                bear_d = d if (np.isnan(bear_d) or d < bear_d) else bear_d
                if inside:
                    flag = -1.0 if flag == 0.0 else flag
        in_zone[t], dist_bull[t], dist_bear[t] = flag, bull_d, bear_d
    return in_zone, dist_bull, dist_bear


def smc_features(
    bars: pd.DataFrame,
    atr: pd.Series,
    *,
    max_age: int = 50,
    disp: int = 3,
    disp_atr_mult: float = 1.5,
) -> pd.DataFrame:
    high = bars["high"].to_numpy(float)
    low = bars["low"].to_numpy(float)
    close = bars["close"].to_numpy(float)
    open_ = bars["open"].to_numpy(float)
    a = atr.to_numpy(float)
    n = len(bars)

    fvg: list[tuple[int, str, float, float]] = []
    for i in range(2, n):
        if low[i] > high[i - 2]:
            fvg.append((i, "bull", high[i - 2], low[i]))
        elif high[i] < low[i - 2]:
            fvg.append((i, "bear", high[i], low[i - 2]))

    ob: list[tuple[int, str, float, float]] = []
    for i in range(disp, n):
        if not np.isfinite(a[i]) or a[i] <= 0:
            continue
        move = close[i] - close[i - disp]
        if move > disp_atr_mult * a[i]:
            # bullish displacement -> last down candle in (i-disp, i]
            for k in range(i, i - disp - 1, -1):
                if close[k] < open_[k]:
                    ob.append((i, "bull", float(low[k]), float(high[k])))
                    break
        elif move < -disp_atr_mult * a[i]:
            for k in range(i, i - disp - 1, -1):
                if close[k] > open_[k]:
                    ob.append((i, "bear", float(low[k]), float(high[k])))
                    break

    fvg_flag, fvg_bull_d, fvg_bear_d = _zone_features(n, close, high, low, a, fvg, max_age)
    ob_flag, ob_bull_d, ob_bear_d = _zone_features(n, close, high, low, a, ob, max_age)

    return pd.DataFrame(
        {
            "smc_in_fvg": fvg_flag,
            "smc_dist_bull_fvg": fvg_bull_d,
            "smc_dist_bear_fvg": fvg_bear_d,
            "smc_in_ob": ob_flag,
            "smc_dist_bull_ob": ob_bull_d,
            "smc_dist_bear_ob": ob_bear_d,
        },
        index=bars.index,
    )
