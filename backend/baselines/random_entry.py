"""Random-entry baseline: random side, random bar, ATR barriers. The bar every
model must clear. Reuses the proof's signal generator so they stay identical."""

from __future__ import annotations

import pandas as pd

from backend.backtest.proof import make_random_signals


def random_entry_signals(
    bars: pd.DataFrame,
    atr_series: pd.Series,
    *,
    n_trades: int = 5000,
    tp_mult: float = 2.0,
    sl_mult: float = 1.0,
    max_hold: int = 24,
    warmup: int = 14,
    seed: int = 0,
    lots: float = 1.0,
) -> pd.DataFrame:
    return make_random_signals(
        bars, n_trades, atr_series=atr_series, tp_mult=tp_mult, sl_mult=sl_mult,
        max_hold=max_hold, seed=seed, warmup=warmup, lots=lots,
    )
