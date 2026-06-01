"""The loss post-mortem must surface cost-aware acceptance metrics (Phase 1): profit
factor, avg win/loss, and how far the realized win rate clears breakeven. These are what
the suggestion engine and the per-timeframe gate reason over, so their arithmetic is
pinned here against a hand-checkable case."""

from __future__ import annotations

import numpy as np

from backend.research.diagnostics import analyze_strategy
from backend.research.spaces import ResearchSpec
from backend.utils.config import SymbolSpec

from tests.conftest import make_canonical_bars

SPEC = SymbolSpec(name="TEST", point=0.01, contract_size=100.0)


class _Costs:
    commission_per_lot = 0.0
    slippage_points = 5.0
    slippage_atr_frac = 0.0
    news_spread_mult = 1.0
    use_recorded_spread = True
    fixed_spread_points = 20.0


def _report():
    bars = make_canonical_bars(n=1500, minutes=240, seed=11)
    spec = ResearchSpec(timeframe="4h", primary="breakout", feature_set_name="legacy",
                        tp=2.0, sl=1.0, max_hold=24, threshold_quantile=0.85,
                        barrier_mode="atr", rr=2.0)
    return analyze_strategy(bars, spec, _Costs(), SPEC, atr_lookback=14, max_hold=24)


def test_new_metrics_present_and_consistent():
    rep = _report()
    assert "error" not in rep, rep
    for k in ("avg_win", "avg_loss", "profit_factor", "edge_over_breakeven"):
        assert k in rep, f"missing {k}"

    # avg_win >= 0 (mean net of winners), avg_loss >= 0 (positive magnitude of losers)
    assert rep["avg_win"] >= 0 and rep["avg_loss"] >= 0

    # edge_over_breakeven must equal win_rate - breakeven_win_rate when both are defined
    if rep["breakeven_win_rate"] is not None and rep["edge_over_breakeven"] is not None:
        expected = round(rep["win_rate"] - rep["breakeven_win_rate"], 3)
        assert abs(rep["edge_over_breakeven"] - expected) <= 1e-6

    # profit_factor sign agrees with net expectancy: PF > 1 <=> avg_net > 0 (when finite)
    if rep["profit_factor"] is not None:
        assert np.isfinite(rep["profit_factor"]) and rep["profit_factor"] >= 0
        if rep["avg_net"] > 0:
            assert rep["profit_factor"] > 1.0
        elif rep["avg_net"] < 0:
            assert rep["profit_factor"] < 1.0
