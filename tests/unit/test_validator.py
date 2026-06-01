import pandas as pd

from backend.data.validator import clean_frame, detect_gaps, validate
from tests.conftest import make_canonical_bars


def test_clean_dedupes_and_sorts():
    b = make_canonical_bars(n=20)
    shuffled = pd.concat([b.iloc[10:], b.iloc[:10], b.iloc[[3]]], ignore_index=True)
    clean, n_removed, was_unsorted = clean_frame(shuffled)
    assert n_removed == 1
    assert was_unsorted is True
    assert clean["time_utc"].is_monotonic_increasing


def test_weekend_gap_classified():
    # Friday 20:00 -> Monday 00:00 on hourly bars.
    times = pd.to_datetime(
        ["2024-01-05 19:00", "2024-01-05 20:00", "2024-01-08 00:00"], utc=True
    )
    df = make_canonical_bars(n=3)
    df["time_utc"] = times
    gaps = detect_gaps(df, "1h")
    assert len(gaps) == 1
    assert gaps[0].kind == "weekend"


def test_intraday_gap_classified():
    # A mid-week hole on Wednesday -> intraday anomaly.
    times = pd.to_datetime(
        ["2024-01-03 10:00", "2024-01-03 11:00", "2024-01-03 18:00"], utc=True
    )
    df = make_canonical_bars(n=3)
    df["time_utc"] = times
    gaps = detect_gaps(df, "1h")
    assert len(gaps) == 1
    assert gaps[0].kind == "intraday"


def test_validate_reports():
    b = make_canonical_bars(n=50)
    clean, report = validate(b, "1h")
    assert report.n_bars == 50
    assert report.n_duplicates_removed == 0
    assert "bars=50" in report.summary()
