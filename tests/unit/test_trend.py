from __future__ import annotations

import numpy as np

from backend.features.trend import trend_features
from backend.utils.indicators import atr
from tests.conftest import make_canonical_bars
from tests.unit.test_triple_barrier import _bars

_COLS = [
    "trend_ema_cascade",
    "trend_ema_slope",
    "trend_supertrend_dir",
    "trend_supertrend_dist",
    "trend_hh_hl",
    "trend_strength",
]


def _ramp(direction: int, n: int = 60) -> list[tuple[float, float, float, float]]:
    """Build an obvious monotone trend: each bar steps by +/-1 with small range."""
    rows = []
    price = 100.0
    for _ in range(n):
        o = price
        price += direction * 1.0
        c = price
        h = max(o, c) + 0.2
        lo = min(o, c) - 0.2
        rows.append((o, h, lo, c))
    return rows


def test_uptrend_signs():
    bars = _bars(_ramp(+1, 60))
    out = trend_features(bars, atr(bars, 14))
    last = out.iloc[-1]
    assert last["trend_ema_cascade"] == 1.0
    assert last["trend_supertrend_dir"] == 1.0


def test_downtrend_signs():
    bars = _bars(_ramp(-1, 60))
    out = trend_features(bars, atr(bars, 14))
    last = out.iloc[-1]
    assert last["trend_ema_cascade"] == -1.0
    assert last["trend_supertrend_dir"] == -1.0


def test_freeze_no_repaint():
    bars = make_canonical_bars(n=420, seed=5)
    full = trend_features(bars, atr(bars, 14))
    trunc_bars = bars.iloc[:320]
    trunc = trend_features(trunc_bars, atr(trunc_bars, 14))
    for col in _COLS:
        assert np.allclose(
            full[col].to_numpy()[210:320],
            trunc[col].to_numpy()[210:320],
            equal_nan=True,
        ), f"{col} repainted"


def test_range_sanity():
    bars = make_canonical_bars(n=300, seed=11)
    out = trend_features(bars, atr(bars, 14))

    strength = out["trend_strength"].to_numpy()
    finite = np.isfinite(strength)
    assert np.all(strength[finite] >= 0.0)
    assert np.all(strength[finite] <= 100.0)

    for col in ("trend_ema_cascade", "trend_supertrend_dir", "trend_hh_hl"):
        vals = out[col].to_numpy()
        finite_v = vals[np.isfinite(vals)]
        assert set(np.unique(finite_v)).issubset({-1.0, 0.0, 1.0}), col
