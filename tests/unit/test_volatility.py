import numpy as np

from backend.features.volatility import volatility_features
from tests.conftest import make_canonical_bars
from tests.unit.test_triple_barrier import _bars


def test_expansion_and_bb_width_basics():
    # 14 quiet bars (range ~1) then one wide bar (range ~12): ratio must exceed 1.
    rows = [(100, 100.5, 99.5, 100)] * 14 + [(100, 106, 94, 100)]
    bars = _bars(rows)
    out = volatility_features(bars, bb_period=20, bb_mult=2.0, range_lookback=14)
    assert out["volx_expansion_ratio"].iloc[-1] > 1.0

    # Constant price -> std 0 -> bb width -> 0.
    const = _bars([(100, 100, 100, 100)] * 25)
    out_c = volatility_features(const, bb_period=20, bb_mult=2.0)
    last = out_c["volx_bb_width"].iloc[-1]
    assert np.isfinite(last)
    assert abs(last) < 1e-9


def test_freeze_no_repaint():
    bars = make_canonical_bars(n=420, seed=5)
    full = volatility_features(bars)
    trunc = volatility_features(bars.iloc[:320])
    for col in ("volx_bb_width", "volx_expansion_ratio"):
        a = full[col].to_numpy()[210:320]
        b = trunc[col].to_numpy()[210:320]
        assert np.allclose(a, b, equal_nan=True), f"{col} repainted"


def test_nonnegative_where_finite():
    bars = make_canonical_bars(n=200, seed=3)
    out = volatility_features(bars)
    for col in ("volx_bb_width", "volx_expansion_ratio"):
        v = out[col].to_numpy()
        finite = v[np.isfinite(v)]
        assert (finite >= 0).all(), f"{col} negative where finite"
