from datetime import datetime

import pandas as pd

from backend.data.timeutils import (
    detect_server_offset_hours,
    server_to_utc,
    tag_sessions,
    timeframe_minutes,
)


def test_timeframe_minutes():
    assert timeframe_minutes("1h") == 60
    assert timeframe_minutes("4h") == 240


def test_detect_offset_matches_probe():
    # Live probe: server 01:00 while real UTC ~22:00 the prior day -> +3.
    server = datetime(2026, 5, 29, 1, 0)
    utc = datetime(2026, 5, 28, 22, 0)
    assert detect_server_offset_hours(server, utc) == 3


def test_server_to_utc_tz_policy_matches_probe():
    # Etc/GMT-3 means UTC+3, so server 01:00 -> UTC 22:00 (prior day).
    s = pd.Series([pd.Timestamp("2026-05-29 01:00")])
    out = server_to_utc(s, policy="tz", server_tz="Etc/GMT-3")
    assert out.iloc[0] == pd.Timestamp("2026-05-28 22:00", tz="UTC")
    assert out.dt.tz is not None


def test_server_to_utc_fixed_policy():
    s = pd.Series([pd.Timestamp("2026-05-29 01:00")])
    out = server_to_utc(s, policy="fixed", offset_hours=3)
    assert out.iloc[0] == pd.Timestamp("2026-05-28 22:00", tz="UTC")


def test_sessions_wrap_midnight():
    # Asia 23:00->07:00 must include 00:00 and 06:00 but not 12:00.
    df = pd.DataFrame(
        {"time_utc": pd.to_datetime(
            ["2024-01-01 00:00", "2024-01-01 06:00", "2024-01-01 12:00"], utc=True
        )}
    )
    sessions = {"asia": {"start": "23:00", "end": "07:00"}, "london": {"start": "07:00", "end": "16:00"}}
    out = tag_sessions(df, sessions)
    assert list(out["session_asia"]) == [True, True, False]
    assert list(out["session_london"]) == [False, False, True]
