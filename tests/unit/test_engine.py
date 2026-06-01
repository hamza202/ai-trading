import numpy as np
import pandas as pd
import pytest

from backend.backtest.costs import CostModel, ZeroCostModel
from backend.backtest.engine import Backtester
from backend.utils.config import CostsCfg, SymbolSpec
from tests.unit.test_triple_barrier import _bars


def _symbol():
    return SymbolSpec(name="XAUUSD.s", point=0.01, contract_size=100.0, tick_value=1.0)


def _signal(entry_idx, side, tp, sl, max_hold=5, lots=1.0):
    return pd.DataFrame(
        [{"entry_idx": entry_idx, "side": side, "tp_level": tp, "sl_level": sl,
          "max_hold_bars": max_hold, "lots": lots}]
    )


def test_long_tp_gross_and_net():
    bars = _bars([(100, 100, 100, 100), (101, 103, 100, 102), (102, 102, 101, 101)])
    costs = CostsCfg(commission_per_lot=0.0, slippage_points=5, use_recorded_spread=True)
    bt = Backtester(bars, CostModel(costs, _symbol()), contract_size=100.0)
    res = bt.run(_signal(0, 1, tp=102, sl=99))
    t = res.trades.iloc[0]
    assert t["outcome"] == "tp"
    # gross: (102-100)*1*100 = 200
    assert t["gross_cash"] == pytest.approx(200.0)
    # cost: round trip 30 (spread 20 + slip 5 each side)
    assert t["cost_cash"] == pytest.approx(30.0)
    assert t["net_cash"] == pytest.approx(170.0)


def test_zero_cost_net_equals_gross():
    bars = _bars([(100, 100, 100, 100), (101, 103, 100, 102)])
    bt = Backtester(bars, ZeroCostModel(CostsCfg(), _symbol()))
    res = bt.run(_signal(0, 1, tp=102, sl=99))
    t = res.trades.iloc[0]
    assert t["cost_cash"] == 0.0
    assert t["net_cash"] == t["gross_cash"]


def test_equity_curve_additive():
    bars = _bars([(100, 100, 100, 100), (101, 103, 100, 102), (102, 102, 101, 101)])
    bt = Backtester(bars, ZeroCostModel(CostsCfg(), _symbol()), initial_equity=10_000.0)
    res = bt.run(_signal(0, 1, tp=102, sl=99))
    assert np.isclose(res.equity.iloc[-1], 10_000.0 + 200.0)


def test_momentum_decay_exit_triggers_when_no_progress():
    bars = _bars(
        [
            (100, 100, 100, 100),   # entry
            (100, 100.05, 99.9, 100.0),
            (100, 100.06, 99.92, 100.0),
            (100, 100.04, 99.9, 99.98),
            (100, 100.03, 99.88, 99.95),
            (99.9, 99.95, 99.8, 99.85),
        ]
    )
    bt = Backtester(bars, ZeroCostModel(CostsCfg(), _symbol()))
    sig = _signal(0, 1, tp=104, sl=99, max_hold=5)
    sig["momentum_decay_bars"] = 3
    sig["momentum_min_progress_r"] = 0.2
    res = bt.run(sig)
    t = res.trades.iloc[0]
    assert t["outcome"] == "momentum_decay"
    assert int(t["exit_idx"]) == 3
