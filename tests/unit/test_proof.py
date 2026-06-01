"""The proof, on synthetic driftless data (fast). Real-data run is scripts/run_proof.py."""

import pytest

from backend.backtest.proof import run_proof
from backend.utils.config import CostsCfg, SymbolSpec
from tests.conftest import make_canonical_bars


def _symbol():
    return SymbolSpec(name="XAUUSD.s", point=0.01, contract_size=100.0, tick_value=1.0)


def test_random_strategy_loses_exactly_costs_wide_barriers():
    """With barriers wide enough that intrabar wick-overshoot is negligible, a random
    strategy has zero gross edge and loses exactly the costs."""
    bars = make_canonical_bars(n=5000, base=2000.0, seed=11)
    costs = CostsCfg(commission_per_lot=0.0, slippage_points=5, use_recorded_spread=True)
    rep = run_proof(
        bars, _symbol(), costs,
        n_trades=1500, n_seeds=6, tp_mult=4.0, sl_mult=4.0, max_hold=48,
    )
    assert rep.no_positive_edge, f"positive edge! gross t={rep.gross_t_stat:.2f}"
    assert rep.unbiased_on_clean_fills, (
        f"gross biased: mean={rep.clean_gross_mean:.4f} t={rep.clean_gross_t_stat:.2f}"
    )
    assert rep.loses_money
    # gross ~ 0  =>  net ~ -costs
    assert rep.net_mean + rep.cost_mean == pytest.approx(rep.gross_mean, abs=3 * (rep.gross_se + 1e-9))
    assert rep.leak_detected, f"leak not detected: leak_gross={rep.leak_gross_mean:.4f}"
    assert rep.verdict() == "PASS"


def test_no_positive_edge_even_with_tight_asymmetric_barriers():
    """The leakage gate is universal: even tight 2:1 barriers (where intrabar stop
    execution adds a realistic NEGATIVE drag) must never show a POSITIVE edge."""
    bars = make_canonical_bars(n=5000, base=2000.0, seed=3)
    costs = CostsCfg(commission_per_lot=0.0, slippage_points=5, use_recorded_spread=True)
    rep = run_proof(bars, _symbol(), costs, n_trades=1500, n_seeds=6, tp_mult=2.0, sl_mult=1.0)
    assert rep.no_positive_edge
    assert rep.loses_money
    assert rep.leak_detected
