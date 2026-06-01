"""Volatility / regime features, including the categorical regime label used by the
decision engine's gating and reported in the signal. All trailing/causal."""

from __future__ import annotations

import numpy as np
import pandas as pd

from backend.utils.indicators import atr

REGIME_NAMES = {0: "ranging", 1: "trending", 2: "high_vol_news"}  # stable machine keys


def regime_features(
    bars: pd.DataFrame,
    *,
    atr_lookback: int = 14,
    atr_ma: int = 100,
    ema_fast: int = 20,
    ema_slow: int = 50,
    trend_atr_thresh: float = 1.0,
    highvol_z_thresh: float = 2.0,
) -> pd.DataFrame:
    close = bars["close"].astype(float)
    a = atr(bars, atr_lookback)
    n = len(bars)

    atr_pct = (a / close).to_numpy(float)
    a_ma = a.rolling(atr_ma, min_periods=atr_ma).mean()
    a_std = a.rolling(atr_ma, min_periods=atr_ma).std()
    vol_comp = (a / a_ma).to_numpy(float)                       # <1 compressed, >1 expanded
    atr_z = ((a - a_ma) / a_std).to_numpy(float)

    efast = close.ewm(span=ema_fast, adjust=False).mean()
    eslow = close.ewm(span=ema_slow, adjust=False).mean()
    safe_a = np.where((a.to_numpy(float) > 0), a.to_numpy(float), np.nan)
    trend = ((efast - eslow).to_numpy(float)) / safe_a          # signed trend strength in ATR
    trend_dir = np.sign(trend)

    regime = np.zeros(n)
    for t in range(n):
        if np.isfinite(atr_z[t]) and atr_z[t] >= highvol_z_thresh:
            regime[t] = 2  # high vol / news
        elif np.isfinite(trend[t]) and abs(trend[t]) >= trend_atr_thresh:
            regime[t] = 1  # trending
        else:
            regime[t] = 0  # ranging

    return pd.DataFrame(
        {
            "regime_atr_pct": atr_pct,
            "regime_vol_compression": vol_comp,
            "regime_atr_z": atr_z,
            "regime_trend": trend,
            "regime_trend_dir": trend_dir,
            "regime_code": regime,
        },
        index=bars.index,
    )
