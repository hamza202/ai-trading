"""Causal volatility features: Bollinger-band width and a true-range expansion ratio.

Strictly trailing (``center=False``, ``min_periods`` == window) so the value at bar
``t`` is computable from data available at ``t``'s close only — no negative shifts, no
centered windows, no whole-series statistics. Passes the freeze / no-repaint test.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from backend.utils.indicators import true_range


def volatility_features(
    bars: pd.DataFrame,
    *,
    bb_period: int = 20,
    bb_mult: float = 2.0,
    range_lookback: int = 14,
) -> pd.DataFrame:
    """Return causal volatility features indexed by ``bars.index``.

    Feature contract
    ----------------
    volx_bb_width
        Definition: Bollinger-band width = (upper - lower) / middle, where
        ``middle = close.rolling(bb_period).mean()``,
        ``std = close.rolling(bb_period).std()`` and
        ``upper/lower = middle ± bb_mult * std``. By construction this equals
        ``2 * bb_mult * std / middle``. ``center=False`` (default).
        Thresholds: none applied here; low width ~ squeeze, high width ~ expansion.
        Lookback: ``bb_period`` bars (default 20). Causal lag = 0.
        Hypothesis: band width proxies the volatility regime; a squeeze
        (low width) tends to precede expansion, informing setup quality.

    volx_expansion_ratio
        Definition: current-bar true range / trailing mean true range =
        ``TR_t / mean(TR, range_lookback)`` where
        ``TR = max(high - low, |high - prev_close|, |low - prev_close|)`` and
        ``prev_close = close.shift(1)``; the trailing mean uses
        ``rolling(range_lookback).mean()`` (includes the current bar).
        Thresholds: > 1 means the current bar is wider than its trailing average.
        Lookback: ``range_lookback`` bars (default 14). Causal lag = 0.
        Hypothesis: an expanding candle marks momentum / initiative entering the
        market, a signal that a move may be developing rather than ranging.
    """
    close = bars["close"].astype(float)

    middle = close.rolling(bb_period, min_periods=bb_period).mean()
    std = close.rolling(bb_period, min_periods=bb_period).std()
    upper = middle + bb_mult * std
    lower = middle - bb_mult * std
    bb_width = (upper - lower) / middle

    tr = true_range(bars)
    tr_mean = tr.rolling(range_lookback, min_periods=range_lookback).mean()
    safe_mean = tr_mean.where(tr_mean > 0, np.nan)
    expansion_ratio = tr / safe_mean

    return pd.DataFrame(
        {
            "volx_bb_width": bb_width.to_numpy(float),
            "volx_expansion_ratio": expansion_ratio.to_numpy(float),
        },
        index=bars.index,
    )
