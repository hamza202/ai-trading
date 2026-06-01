"""walk_forward must run end-to-end on synthetic bars, return the documented shape,
and degrade gracefully (empty result, no exception) when events are too sparse."""

from __future__ import annotations

import numpy as np

from backend.labeling.triple_barrier import BarrierConfig
from backend.research.spaces import feature_set
from backend.research.walk_forward import WalkForwardResult, spec_hash, walk_forward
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


def test_spec_hash_is_stable_and_order_invariant():
    bcfg = BarrierConfig(2.0, 1.0, 24)
    h1 = spec_hash(timeframe="4h", primary="breakout", feature_subset=["b", "a"],
                   barrier_cfg=bcfg, threshold_quantile=0.75, model="gbm", calib_method="isotonic")
    h2 = spec_hash(timeframe="4h", primary="breakout", feature_subset=["a", "b"],
                   barrier_cfg=bcfg, threshold_quantile=0.75, model="gbm", calib_method="isotonic")
    assert h1 == h2  # feature order must not change identity
    h3 = spec_hash(timeframe="1h", primary="breakout", feature_subset=["a", "b"],
                   barrier_cfg=bcfg, threshold_quantile=0.75, model="gbm", calib_method="isotonic")
    assert h1 != h3


def test_walk_forward_runs_and_returns_shape():
    bars = make_canonical_bars(n=2000, minutes=240, seed=11)
    r = walk_forward(bars, SPEC, _Costs(), timeframe="4h", primary="breakout",
                     feature_subset=feature_set("legacy"), barrier_cfg=BarrierConfig(2.0, 1.0, 24),
                     n_blocks=5, min_train_blocks=2)
    assert isinstance(r, WalkForwardResult)
    assert r.n_events >= 0
    assert isinstance(r.has_trades, bool)
    # whatever the outcome, pooled net is finite and the gated series length matches n_gated
    assert np.isfinite(r.pooled_net_mean)
    assert len(r.gated_net_series) == r.n_gated


def test_walk_forward_empty_on_too_few_events():
    bars = make_canonical_bars(n=120, minutes=240, seed=3)
    r = walk_forward(bars, SPEC, _Costs(), timeframe="4h", primary="sweep",
                     feature_subset=feature_set("legacy"), n_blocks=6, min_train_blocks=2)
    assert r.n_folds_used == 0 and r.n_gated == 0
