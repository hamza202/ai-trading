"""Time handling: server-clock -> UTC, and UTC session tagging.

MT5 ``copy_rates`` returns timestamps in the broker's SERVER time, not UTC.
Getting this wrong silently shifts every bar and corrupts sessions and labels,
so all conversion is centralized here and the canonical store is always UTC.

Conversion policies (config ``time.policy``):
  * ``tz``    -- treat the naive server clock as IANA zone ``server_tz``; DST is
                 handled by ``zoneinfo``. Preferred when the broker's zone is known.
  * ``fixed`` -- subtract a constant ``server_utc_offset_hours`` (no DST).
  * ``auto``  -- like ``fixed`` but the offset is detected at connect time and
                 passed in; historical DST transitions are NOT modeled (logged).

Known limitation: a fixed offset is exact only if the broker does not observe
DST. For an EU-DST broker set ``server_tz: Europe/Bucharest`` (EET/EEST) under
the ``tz`` policy for historically correct conversion.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from zoneinfo import ZoneInfo

import pandas as pd

# Minutes per timeframe label. Single source of truth used across the backend.
TIMEFRAME_MINUTES: dict[str, int] = {
    "1m": 1,
    "5m": 5,
    "15m": 15,
    "30m": 30,
    "1h": 60,
    "4h": 240,
    "1d": 1440,
}


def timeframe_minutes(tf: str) -> int:
    try:
        return TIMEFRAME_MINUTES[tf]
    except KeyError as exc:
        raise ValueError(f"unknown timeframe {tf!r}; known: {list(TIMEFRAME_MINUTES)}") from exc


def detect_server_offset_hours(server_now: datetime, utc_now: datetime) -> int:
    """Detect the current server->UTC offset in whole hours.

    Both inputs are naive wall-clock datetimes captured at (approximately) the
    same instant: ``server_now`` from the terminal, ``utc_now`` from the OS UTC
    clock. Returns hours to ADD to UTC to get server time (e.g. +3).
    """
    delta = (server_now - utc_now).total_seconds() / 3600.0
    return int(round(delta))


def server_to_utc(
    times: pd.Series,
    *,
    policy: str,
    server_tz: str = "Etc/GMT-3",
    offset_hours: int = 3,
) -> pd.Series:
    """Convert a Series of naive server-time datetimes to tz-aware UTC.

    The result is timezone-aware (UTC). Conversion never depends on future data,
    so it is fully causal.
    """
    s = pd.to_datetime(times)
    if s.dt.tz is not None:
        # Already tz-aware: normalize to UTC and return.
        return s.dt.tz_convert("UTC")

    if policy == "tz":
        zone = ZoneInfo(server_tz)
        return s.dt.tz_localize(zone, nonexistent="shift_forward", ambiguous=True).dt.tz_convert(
            "UTC"
        )
    if policy in ("fixed", "auto"):
        utc_naive = s - timedelta(hours=offset_hours)
        return utc_naive.dt.tz_localize("UTC")
    raise ValueError(f"unknown time policy {policy!r}")


def _hhmm_to_minutes(hhmm: str) -> int:
    h, m = hhmm.split(":")
    return int(h) * 60 + int(m)


def _in_window(minute_of_day: pd.Series, start: str, end: str) -> pd.Series:
    """Membership in a [start, end) UTC window, handling midnight wrap-around."""
    s = _hhmm_to_minutes(start)
    e = _hhmm_to_minutes(end)
    if s <= e:
        return (minute_of_day >= s) & (minute_of_day < e)
    # wraps past midnight (e.g. Asia 23:00 -> 07:00)
    return (minute_of_day >= s) | (minute_of_day < e)


def tag_sessions(df_utc: pd.DataFrame, sessions_utc: dict, time_col: str = "time_utc") -> pd.DataFrame:
    """Add a boolean column per named session (causal: depends on the bar's own UTC time)."""
    out = df_utc.copy()
    t = pd.to_datetime(out[time_col], utc=True)
    minute_of_day = t.dt.hour * 60 + t.dt.minute
    for name, win in sessions_utc.items():
        start = win["start"] if isinstance(win, dict) else win.start
        end = win["end"] if isinstance(win, dict) else win.end
        out[f"session_{name}"] = _in_window(minute_of_day, start, end).astype(bool)
    return out


def utc_now_naive() -> datetime:
    return datetime.now(UTC).replace(tzinfo=None)
