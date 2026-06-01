"""Volume/flow proxies. NOTE: MT5 tick_volume is NOT real traded volume — it counts
price changes. These are approximations and documented as such (feature-contract).
All trailing/causal."""

from __future__ import annotations

import numpy as np
import pandas as pd


def volume_features(bars: pd.DataFrame, *, vol_z_lookback: int = 50, cvd_window: int = 20) -> pd.DataFrame:
    tv = bars["tick_volume"].astype(float)
    close = bars["close"].astype(float)
    open_ = bars["open"].astype(float)

    tv_ma = tv.rolling(vol_z_lookback, min_periods=vol_z_lookback).mean()
    tv_std = tv.rolling(vol_z_lookback, min_periods=vol_z_lookback).std()
    tv_z = ((tv - tv_ma) / tv_std).to_numpy(float)

    # CVD proxy: signed tick volume by candle direction, rolled (stationary, not cumulative).
    signed = np.where(close > open_, tv, np.where(close < open_, -tv, 0.0))
    cvd = pd.Series(signed, index=bars.index).rolling(cvd_window, min_periods=cvd_window).sum()
    cvd_norm = (cvd / tv.rolling(cvd_window, min_periods=cvd_window).sum().abs().replace(0, np.nan)).to_numpy(float)

    return pd.DataFrame(
        {"vol_tick_z": tv_z, "vol_cvd_norm": cvd_norm},
        index=bars.index,
    )
