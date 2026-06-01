"""Daily-anchored VWAP features (causal) — a genuinely new family not in the prior set.

VWAP and its volume-weighted standard-deviation bands are a standard gold-scalping tool
(premium/discount vs the volume-weighted average). Anchored to the UTC day: at bar t the
cumulative sums include only bars of the same day up to and including t — strictly
causal, reset each day. Appending future bars cannot change a past bar's value
(cumsum within a completed day is fixed; within the live day it only uses bars <= t),
so the freeze test passes.

MT5 caveat (leakage-audit): tick_volume is NOT real traded volume — this VWAP is an
approximation built on tick counts. Documented, not trusted blindly.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

_VWAP_COLS = ["vwap_dist_atr", "vwap_band_pos"]


def vwap_features(bars: pd.DataFrame, atr_series: pd.Series, *, n_std: float = 2.0) -> pd.DataFrame:
    """Return daily-anchored VWAP features aligned 1:1 to ``bars`` (causal).

    Feature contract
    ----------------
    vwap_dist_atr
        Definition: (close - VWAP_day) / ATR, signed. VWAP_day = cumsum(typical*vol) /
        cumsum(vol) within the UTC day, typical = (H+L+C)/3, vol = tick_volume (>=1).
        Lookback: intraday (resets daily). Causal lag = 0. Hypothesis: distance from the
        session's volume-weighted fair value conditions mean-reversion vs continuation.
    vwap_band_pos
        Definition: (close - VWAP_day) / (n_std * sigma_day), sigma_day = sqrt of the
        volume-weighted variance of typical price around VWAP, cumulative within the day.
        > 1 = above the upper band, < -1 = below the lower band. Causal lag = 0.
        Hypothesis: band extremes mark stretched conditions (fade) or breakouts (follow).
    """
    t = pd.to_datetime(bars["time_utc"], utc=True)
    day = t.dt.floor("D")
    close = bars["close"].astype(float)
    typical = (bars["high"].astype(float) + bars["low"].astype(float) + close) / 3.0
    vol = bars["tick_volume"].astype(float).clip(lower=1.0)

    g = day  # group key
    cum_v = vol.groupby(g).cumsum()
    cum_pv = (typical * vol).groupby(g).cumsum()
    cum_pv2 = (typical * typical * vol).groupby(g).cumsum()
    vwap = cum_pv / cum_v
    var = (cum_pv2 / cum_v) - vwap ** 2
    sigma = np.sqrt(var.clip(lower=0.0))

    a = atr_series.to_numpy(float)
    safe_a = np.where(np.isfinite(a) & (a > 0), a, np.nan)
    band = n_std * sigma.to_numpy(float)
    safe_band = np.where(np.isfinite(band) & (band > 0), band, np.nan)

    return pd.DataFrame(
        {
            "vwap_dist_atr": (close.to_numpy(float) - vwap.to_numpy(float)) / safe_a,
            "vwap_band_pos": (close.to_numpy(float) - vwap.to_numpy(float)) / safe_band,
        },
        index=bars.index,
    )
