"""Always-long (buy-and-hold) baseline: one long held across the whole sample.

Captures gold's directional drift — a strong reference, since gold trended up
hard over the sample. Any 'smart' long-biased strategy must beat simply holding.
Implemented as a single trade with unreachable barriers so the engine exits it at
the vertical (end of data).
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def buy_and_hold_signals(bars: pd.DataFrame, *, warmup: int = 14, lots: float = 1.0) -> pd.DataFrame:
    n = len(bars)
    return pd.DataFrame(
        [{
            "entry_idx": warmup,
            "side": 1,
            "tp_level": np.inf,   # never hit
            "sl_level": -np.inf,  # never hit
            "max_hold_bars": n,   # exit at end of data
            "lots": lots,
        }]
    )


def periodic_long_signals(
    bars: pd.DataFrame,
    atr_series: pd.Series,
    *,
    every: int = 24,
    tp_mult: float = 2.0,
    sl_mult: float = 1.0,
    max_hold: int = 24,
    warmup: int = 14,
    lots: float = 1.0,
) -> pd.DataFrame:
    """Long every `every` bars with ATR barriers — an 'always trying to be long' bar."""
    close = bars["close"].to_numpy(float)
    a = atr_series.to_numpy(float)
    rows = []
    for ei in range(warmup, len(bars) - max_hold - 1, every):
        vol = a[ei]
        if not np.isfinite(vol) or vol <= 0:
            continue
        entry = close[ei]
        rows.append({"entry_idx": ei, "side": 1, "tp_level": entry + tp_mult * vol,
                     "sl_level": entry - sl_mult * vol, "max_hold_bars": max_hold, "lots": lots})
    return pd.DataFrame(rows)
