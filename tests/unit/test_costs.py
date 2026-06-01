import pytest

from backend.backtest.costs import CostModel, ZeroCostModel
from backend.utils.config import CostsCfg, SymbolSpec


def _symbol():
    return SymbolSpec(name="XAUUSD.s", point=0.01, contract_size=100.0, tick_value=1.0)


def test_per_fill_cash_known_values():
    costs = CostsCfg(commission_per_lot=0.0, slippage_points=5, use_recorded_spread=True)
    cm = CostModel(costs, _symbol())
    # half spread: 20pts*0.01/2 = 0.10 ; slippage: 5*0.01 = 0.05 ; sum 0.15 * 1 lot * 100 = 15.0
    assert cm.per_fill_cash(1.0, 20) == pytest.approx(15.0)
    # round trip = 30
    assert cm.per_fill_cash(1.0, 20) * 2 == pytest.approx(30.0)


def test_commission_added_per_fill():
    costs = CostsCfg(commission_per_lot=3.0, slippage_points=0, use_recorded_spread=True)
    cm = CostModel(costs, _symbol())
    # half spread only: 0.10*100 = 10 ; + commission 3 = 13
    assert cm.per_fill_cash(1.0, 20) == pytest.approx(13.0)


def test_fixed_spread_when_not_using_recorded():
    costs = CostsCfg(use_recorded_spread=False, fixed_spread_points=20, slippage_points=0)
    cm = CostModel(costs, _symbol())
    # bar spread ignored; uses fixed 20
    assert cm.per_fill_cash(1.0, 999) == pytest.approx(10.0)


def test_zero_cost_model():
    cm = ZeroCostModel(CostsCfg(), _symbol())
    assert cm.per_fill_cash(1.0, 200) == 0.0
