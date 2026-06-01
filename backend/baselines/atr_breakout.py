"""ATR-breakout baseline: a simple, real rule (not random) to clear.

Go long when the close breaks above the prior-N-bar high; short when it breaks
below the prior-N-bar low. Barriers are ATR multiples. Everything is causal:
the breakout level uses the PRIOR N bars (rolling_high/low are shifted), and the
ATR is trailing.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from backend.utils.indicators import atr, rolling_high, rolling_low


def atr_breakout_signals(
    bars: pd.DataFrame,
    *,
    lookback: int = 20,
    atr_lookback: int = 14,
    tp_mult: float = 2.0,
    sl_mult: float = 1.0,
    max_hold: int = 24,
    lots: float = 1.0,
    cooldown: int = 1,
) -> pd.DataFrame:
    a = atr(bars, atr_lookback).to_numpy(float)
    hi = rolling_high(bars, lookback).to_numpy(float)  # prior-N high (shifted, causal)
    lo = rolling_low(bars, lookback).to_numpy(float)
    close = bars["close"].to_numpy(float)
    n = len(bars)
    rows = []
    last_entry = -10**9
    for ei in range(max(lookback, atr_lookback), n - max_hold - 1):
        if ei - last_entry < cooldown:
            continue
        vol = a[ei]
        if not np.isfinite(vol) or vol <= 0 or not np.isfinite(hi[ei]) or not np.isfinite(lo[ei]):
            continue
        side = 0
        if close[ei] > hi[ei]:
            side = 1
        elif close[ei] < lo[ei]:
            side = -1
        if side == 0:
            continue
        entry = close[ei]
        if side > 0:
            tp, sl = entry + tp_mult * vol, entry - sl_mult * vol
        else:
            tp, sl = entry - tp_mult * vol, entry + sl_mult * vol
        rows.append({"entry_idx": ei, "side": side, "tp_level": tp, "sl_level": sl,
                     "max_hold_bars": max_hold, "lots": lots})
        last_entry = ei
    return pd.DataFrame(rows)
