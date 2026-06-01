"""Data hygiene: de-duplication, ordering, and gap detection.

Markets have legitimate breaks (weekends, the daily rollover/maintenance window),
so gaps are *reported*, not treated as fatal. Weekend gaps are tagged as expected.
All checks are causal (row vs earlier rows only).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import timedelta

import pandas as pd

from .timeutils import timeframe_minutes


@dataclass
class Gap:
    prev: pd.Timestamp
    next: pd.Timestamp
    minutes: float
    kind: str  # "weekend" | "intraday"


@dataclass
class ValidationReport:
    n_bars: int
    n_duplicates_removed: int
    was_unsorted: bool
    gaps: list[Gap] = field(default_factory=list)

    @property
    def n_weekend_gaps(self) -> int:
        return sum(1 for g in self.gaps if g.kind == "weekend")

    @property
    def n_intraday_gaps(self) -> int:
        return sum(1 for g in self.gaps if g.kind == "intraday")

    def summary(self) -> str:
        return (
            f"bars={self.n_bars} dups_removed={self.n_duplicates_removed} "
            f"unsorted={self.was_unsorted} gaps(weekend={self.n_weekend_gaps},"
            f"intraday={self.n_intraday_gaps})"
        )


def clean_frame(
    df: pd.DataFrame, *, time_col: str = "time_utc", drop_duplicates: bool = True
) -> tuple[pd.DataFrame, int, bool]:
    """Sort ascending by time and drop duplicate timestamps (keep last).

    Returns (clean_df, n_duplicates_removed, was_unsorted).
    """
    t = pd.to_datetime(df[time_col], utc=True)
    was_unsorted = not t.is_monotonic_increasing
    out = df.copy()
    out[time_col] = t
    out = out.sort_values(time_col, kind="mergesort")
    n_removed = 0
    if drop_duplicates:
        before = len(out)
        out = out.drop_duplicates(subset=[time_col], keep="last")
        n_removed = before - len(out)
    return out.reset_index(drop=True), n_removed, was_unsorted


def _spans_weekend(prev: pd.Timestamp, nxt: pd.Timestamp) -> bool:
    """True if the open interval (prev, nxt) contains any Saturday (UTC)."""
    day = (prev.normalize() + timedelta(days=1))
    while day < nxt:
        if day.weekday() == 5:  # Saturday
            return True
        day += timedelta(days=1)
    return False


def detect_gaps(
    df: pd.DataFrame,
    timeframe: str,
    *,
    time_col: str = "time_utc",
    max_gap_multiple: float = 1.5,
) -> list[Gap]:
    """Find consecutive-bar gaps larger than ``max_gap_multiple`` * timeframe step."""
    step = timeframe_minutes(timeframe)
    t = pd.to_datetime(df[time_col], utc=True).reset_index(drop=True)
    diffs = t.diff().dt.total_seconds() / 60.0
    gaps: list[Gap] = []
    threshold = step * max_gap_multiple
    for i in range(1, len(t)):
        gap_min = diffs.iloc[i]
        if gap_min > threshold:
            prev, nxt = t.iloc[i - 1], t.iloc[i]
            kind = "weekend" if _spans_weekend(prev, nxt) else "intraday"
            gaps.append(Gap(prev=prev, next=nxt, minutes=float(gap_min), kind=kind))
    return gaps


def validate(
    df: pd.DataFrame,
    timeframe: str,
    *,
    time_col: str = "time_utc",
    max_gap_multiple: float = 1.5,
    drop_duplicates: bool = True,
) -> tuple[pd.DataFrame, ValidationReport]:
    """Clean then report. Returns (clean_df, report)."""
    clean, n_removed, was_unsorted = clean_frame(
        df, time_col=time_col, drop_duplicates=drop_duplicates
    )
    gaps = detect_gaps(clean, timeframe, time_col=time_col, max_gap_multiple=max_gap_multiple)
    report = ValidationReport(
        n_bars=len(clean),
        n_duplicates_removed=n_removed,
        was_unsorted=was_unsorted,
        gaps=gaps,
    )
    return clean, report
