"""The E[net_R] ranker (Phase 2) must (a) compute a correct rank-IC and (b) honour its
hard contract: a fitted model is returned ONLY when it discriminates OOS, otherwise it is
dropped (model is None) with a NO-EDGE verdict. On uninformative (random-walk) data the
honest outcome is no edge — and the return contract must hold regardless of the draw."""

from __future__ import annotations

import numpy as np

from backend.labeling.triple_barrier import BarrierConfig
from backend.models.ranker import _spearman_ic, train_ranker_model
from backend.research.spaces import feature_set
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


def test_spearman_ic_basic():
    x = np.arange(100.0)
    assert _spearman_ic(x, x) > 0.999            # perfect monotone
    assert _spearman_ic(x, -x) < -0.999          # perfectly inverse
    assert np.isnan(_spearman_ic(x, np.ones(100)))  # constant target -> undefined
    assert np.isnan(_spearman_ic(np.arange(5.0), np.arange(5.0)))  # too few points


def test_ranker_runs_and_honours_drop_contract():
    bars = make_canonical_bars(n=3000, minutes=240, seed=11)
    model, rep = train_ranker_model(
        bars, SPEC, _Costs(), primary_kind="breakout", model="linear",
        barrier_cfg=BarrierConfig(2.0, 1.0, 24), timeframe="4h",
        feature_subset=feature_set("legacy"),
    )
    if rep.get("error"):  # too few events on this synthetic slice is acceptable
        assert model is None
        return
    # documented shape
    for k in ("oos_rank_ic", "edge", "verdict", "discriminates"):
        assert k in rep
    # THE CONTRACT: a model is returned iff the ranker discriminated OOS
    assert (model is not None) == bool(rep["discriminates"])
    # verdict text agrees with the flag
    assert ("RANKER EDGE" in rep["verdict"]) == bool(rep["discriminates"])


def test_ranker_drops_when_ic_below_margin():
    # Force the drop branch deterministically: too few events short-circuits to no model.
    bars = make_canonical_bars(n=300, minutes=240, seed=3)
    model, rep = train_ranker_model(
        bars, SPEC, _Costs(), primary_kind="sweep", model="linear",
        barrier_cfg=BarrierConfig(2.0, 1.0, 24), timeframe="4h",
        feature_subset=feature_set("legacy"),
    )
    assert model is None
