"""Canonical OHLCV schema and structural validation.

The canonical bar frame is the single contract every downstream module relies on:

    time_utc      datetime64[ns, UTC]   tz-aware, ascending, unique
    open          float64               > 0
    high          float64               >= open, close, low
    low           float64               <= open, close, high
    close         float64               > 0
    tick_volume   int64                 >= 0
    spread_points int64                 >= 0   (broker-recorded spread, in points)
    real_volume   int64                 >= 0   (often 0 for CFD/FX)

Validation is structural only and fully causal (each row checked independently
or against earlier rows). It never inspects future bars.
"""

from __future__ import annotations

import pandas as pd

OHLC = ["open", "high", "low", "close"]
CANONICAL_COLUMNS = ["time_utc", *OHLC, "tick_volume", "spread_points", "real_volume"]


class SchemaError(ValueError):
    """Raised when a frame does not satisfy the canonical schema."""


def validate_schema(df: pd.DataFrame, *, name: str = "bars") -> pd.DataFrame:
    """Validate and return the frame with canonical dtypes. Raises SchemaError."""
    missing = [c for c in CANONICAL_COLUMNS if c not in df.columns]
    if missing:
        raise SchemaError(f"{name}: missing columns {missing}")

    out = df[CANONICAL_COLUMNS].copy()

    # time_utc must be tz-aware UTC.
    t = pd.to_datetime(out["time_utc"], utc=True)
    out["time_utc"] = t
    if t.isna().any():
        raise SchemaError(f"{name}: time_utc contains NaT")
    if not t.is_monotonic_increasing:
        raise SchemaError(f"{name}: time_utc not sorted ascending")
    if t.duplicated().any():
        raise SchemaError(f"{name}: duplicate time_utc values")

    for c in OHLC:
        out[c] = out[c].astype("float64")
        if out[c].isna().any():
            raise SchemaError(f"{name}: NaN in {c}")
        if (out[c] <= 0).any():
            raise SchemaError(f"{name}: non-positive price in {c}")

    for c in ("tick_volume", "spread_points", "real_volume"):
        out[c] = out[c].astype("int64")
        if (out[c] < 0).any():
            raise SchemaError(f"{name}: negative {c}")

    # OHLC internal consistency.
    hi, lo = out["high"], out["low"]
    if (hi < lo).any():
        raise SchemaError(f"{name}: high < low on some bars")
    if (hi < out["open"]).any() or (hi < out["close"]).any():
        raise SchemaError(f"{name}: high below open/close on some bars")
    if (lo > out["open"]).any() or (lo > out["close"]).any():
        raise SchemaError(f"{name}: low above open/close on some bars")

    return out.reset_index(drop=True)
