"""Shared pytest fixtures: deterministic synthetic bars (no MT5 needed)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest


def make_canonical_bars(
    n: int = 200,
    start: str = "2024-01-01 00:00",
    minutes: int = 60,
    base: float = 2000.0,
    seed: int = 7,
    spread_points: int = 20,
) -> pd.DataFrame:
    """Build a valid canonical OHLCV frame with a gentle random walk."""
    rng = np.random.default_rng(seed)
    times = pd.date_range(start=start, periods=n, freq=f"{minutes}min", tz="UTC")
    steps = rng.normal(0, 1.0, size=n).cumsum()
    close = base + steps
    open_ = np.concatenate([[base], close[:-1]])
    span = np.abs(rng.normal(0, 0.8, size=n)) + 0.5
    high = np.maximum(open_, close) + span
    low = np.minimum(open_, close) - span
    return pd.DataFrame(
        {
            "time_utc": times,
            "open": open_,
            "high": high,
            "low": low,
            "close": close,
            "tick_volume": rng.integers(100, 5000, size=n),
            "spread_points": np.full(n, spread_points, dtype=int),
            "real_volume": np.zeros(n, dtype=int),
        }
    )


@pytest.fixture
def bars() -> pd.DataFrame:
    return make_canonical_bars()
