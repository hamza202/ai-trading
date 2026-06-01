import pandas as pd

from backend.data.ingest import raw_to_canonical
from backend.utils.config import load_config


def _raw_frame():
    # Mimic a bridge raw frame: SERVER-time 'time' plus OHLCV + spread_points.
    return pd.DataFrame(
        {
            "time": pd.to_datetime(["2026-05-29 00:00", "2026-05-29 01:00"]),
            "open": [4500.0, 4501.0],
            "high": [4505.0, 4506.0],
            "low": [4498.0, 4499.0],
            "close": [4501.0, 4502.0],
            "tick_volume": [1000, 1200],
            "spread_points": [20, 20],
            "real_volume": [0, 0],
        }
    )


def test_raw_to_canonical_converts_server_to_utc():
    cfg, _ = load_config("config")  # policy tz, server_tz Etc/GMT-3 (UTC+3)
    canon = raw_to_canonical(_raw_frame(), cfg, offset_hours=3)
    # server 01:00 -> UTC 22:00 prior day (matches the live probe)
    assert canon["time_utc"].iloc[1] == pd.Timestamp("2026-05-28 22:00", tz="UTC")
    assert list(canon.columns)[0] == "time_utc"
    assert canon["time_utc"].is_monotonic_increasing


def test_raw_to_canonical_fixed_policy():
    cfg, _ = load_config("config")
    cfg.time.policy = "fixed"
    cfg.time.server_utc_offset_hours = 3
    canon = raw_to_canonical(_raw_frame(), cfg, offset_hours=3)
    assert canon["time_utc"].iloc[0] == pd.Timestamp("2026-05-28 21:00", tz="UTC")
