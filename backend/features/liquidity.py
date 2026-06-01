"""Liquidity features: stop-hunt sweeps of confirmed swings, and prior-day levels.

Sweep at bar t: price wicks BEYOND the last confirmed swing then closes back inside
it (a classic liquidity grab). Causal — uses swings confirmed before t and bar t's
own OHLC. Prior-day high/low use the fully-completed previous UTC day.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .structure import _step_last_confirmed, find_confirmed_swings


def _prior_day_levels(bars: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    t = pd.to_datetime(bars["time_utc"], utc=True)
    date = t.dt.date
    daily = bars.assign(_d=date.values).groupby("_d").agg(h=("high", "max"), l=("low", "min"))
    prev = daily.shift(1)  # previous day's levels, known throughout the current day
    ph = bars.assign(_d=date.values)["_d"].map(prev["h"]).to_numpy(float)
    pl = bars.assign(_d=date.values)["_d"].map(prev["l"]).to_numpy(float)
    return ph, pl


def liquidity_features(
    bars: pd.DataFrame, atr: pd.Series, *, left: int = 3, right: int = 3, sweep_window: int = 12
) -> pd.DataFrame:
    high = bars["high"].to_numpy(float)
    low = bars["low"].to_numpy(float)
    close = bars["close"].to_numpy(float)
    a = atr.to_numpy(float)
    n = len(bars)

    sh, sl = find_confirmed_swings(high, low, left, right)
    sh_price, _ = _step_last_confirmed(n, sh)
    sl_price, _ = _step_last_confirmed(n, sl)

    sweep_dir = np.zeros(n)
    bars_since_sweep = np.full(n, np.nan)
    last_sweep = np.nan
    for t in range(n):
        d = 0
        if np.isfinite(sh_price[t]) and high[t] > sh_price[t] and close[t] < sh_price[t]:
            d = -1  # buy-side liquidity above swept -> bearish implication
        elif np.isfinite(sl_price[t]) and low[t] < sl_price[t] and close[t] > sl_price[t]:
            d = 1   # sell-side liquidity below swept -> bullish implication
        if d != 0:
            last_sweep = t
            sweep_dir[t] = d
        bars_since_sweep[t] = (t - last_sweep) if np.isfinite(last_sweep) else np.nan

    sweep_recent = np.where(
        np.isfinite(bars_since_sweep) & (bars_since_sweep <= sweep_window), 1.0, 0.0
    )

    ph, pl = _prior_day_levels(bars)
    safe = np.where((a > 0) & np.isfinite(a), a, np.nan)
    dist_pdh = (ph - close) / safe
    dist_pdl = (close - pl) / safe

    return pd.DataFrame(
        {
            "liq_sweep_dir": sweep_dir,
            "liq_sweep_recent": sweep_recent,
            "liq_dist_prior_day_high": dist_pdh,
            "liq_dist_prior_day_low": dist_pdl,
        },
        index=bars.index,
    )
