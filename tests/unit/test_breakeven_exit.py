"""T5 breakeven exit overlay (backend/backtest/engine._resolve_breakeven).

Once price has moved +breakeven_r * risk in our favour, the stop ratchets to entry for all
SUBSEQUENT bars. Arming is conservative (only AFTER the bar that reaches the trigger), so it
never assumes intrabar order helped us. These tests pin the three outcomes down exactly.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from backend.backtest.costs import ZeroCostModel
from backend.backtest.engine import Backtester, _resolve_breakeven


def test_breakeven_arms_then_exits_at_entry():
    # LONG entry=100, sl=99 (risk 1), tp=102, be_r=0.8 -> trigger 100.8.
    # bar1 reaches 101 (>=trigger) -> arm; bar2 dips to 99.8 (<=entry) -> breakeven at 100.
    high = np.array([100.0, 101.0, 100.2, 100.0])
    low = np.array([100.0, 100.1, 99.8, 99.9])
    out = _resolve_breakeven(high, low, 1, 3, 1, 102.0, 99.0, 100.0, 0.8, "sl_first")
    assert out is not None
    idx, outcome, price, _straddle = out
    assert outcome == "breakeven" and price == 100.0 and idx == 2


def test_breakeven_not_armed_takes_original_sl():
    # trigger 100.8 never reached; original sl (99) is hit -> normal sl, NOT breakeven.
    high = np.array([100.0, 100.3, 100.2])
    low = np.array([100.0, 99.5, 98.9])
    out = _resolve_breakeven(high, low, 1, 2, 1, 102.0, 99.0, 100.0, 0.8, "sl_first")
    idx, outcome, price, _ = out
    assert outcome == "sl" and price == 99.0


def test_breakeven_reaches_tp():
    high = np.array([100.0, 102.5])  # bar1 hits tp 102 first
    low = np.array([100.0, 100.0])
    out = _resolve_breakeven(high, low, 1, 1, 1, 102.0, 99.0, 100.0, 0.8, "sl_first")
    idx, outcome, price, _ = out
    assert outcome == "tp" and price == 102.0


def test_breakeven_short_side():
    # SHORT entry=100, sl=101 (risk 1), tp=98, be_r=0.8 -> trigger 99.2.
    # bar1 low 99.0 (<=trigger) -> arm; bar2 high 100.1 (>=entry) -> breakeven at 100.
    high = np.array([100.0, 99.9, 100.1])
    low = np.array([100.0, 99.0, 99.8])
    out = _resolve_breakeven(high, low, 1, 2, -1, 98.0, 101.0, 100.0, 0.8, "sl_first")
    idx, outcome, price, _ = out
    assert outcome == "breakeven" and price == 100.0


def test_backtester_breakeven_reduces_loss_vs_plain_stop():
    """Integration: the SAME losing path nets a smaller loss WITH breakeven (exits ~flat,
    paying only costs) than without (full stop loss)."""
    n = 6
    times = pd.date_range("2025-01-01", periods=n, freq="h", tz="UTC")
    # LONG from close=100: goes up to 101 (arms BE at 0.8R=100.8), then back down to 99.
    high = [100.0, 101.0, 100.5, 100.0, 99.5, 99.0]
    low = [100.0, 100.2, 99.9, 99.6, 99.2, 98.9]
    close = [100.0, 100.8, 100.0, 99.7, 99.3, 99.0]
    bars = pd.DataFrame({"time_utc": times, "open": close, "high": high, "low": low,
                         "close": close, "spread_points": [10.0] * n})
    bt = Backtester(bars, ZeroCostModel({}, _Sym()), contract_size=100.0)
    sig_plain = pd.DataFrame([{"entry_idx": 0, "side": 1, "tp_level": 102.0, "sl_level": 99.0,
                               "max_hold_bars": 5, "lots": 1.0}])
    sig_be = sig_plain.assign(breakeven_r=0.8)
    plain = bt.run(sig_plain).trades.iloc[0]
    be = bt.run(sig_be).trades.iloc[0]
    assert plain["outcome"] == "sl"
    assert be["outcome"] == "breakeven"
    assert be["net_cash"] > plain["net_cash"], "breakeven should lose less than a full stop"


class _Sym:
    point = 0.01
    contract_size = 100.0
