import pandas as pd
import pytest

from backend.data.schema import SchemaError, validate_schema
from tests.conftest import make_canonical_bars


def test_valid_bars_pass(bars):
    out = validate_schema(bars)
    assert list(out.columns)[0] == "time_utc"
    assert out["time_utc"].dt.tz is not None


def test_missing_column_raises(bars):
    with pytest.raises(SchemaError):
        validate_schema(bars.drop(columns=["spread_points"]))


def test_unsorted_raises():
    b = make_canonical_bars(n=10)
    b = b.iloc[::-1]  # reverse -> not monotonic
    with pytest.raises(SchemaError):
        validate_schema(b)


def test_duplicate_time_raises():
    b = make_canonical_bars(n=10)
    b = pd.concat([b, b.iloc[[5]]]).sort_values("time_utc")
    with pytest.raises(SchemaError):
        validate_schema(b)


def test_high_below_low_raises(bars):
    bad = bars.copy()
    bad.loc[3, "high"] = bad.loc[3, "low"] - 1.0
    with pytest.raises(SchemaError):
        validate_schema(bad)
