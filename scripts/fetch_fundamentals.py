"""Fetch FREE gold-driver data from FRED and ingest it into the external store.

Gold's fundamental drivers (more predictive than its own candles):
  * DFII10   — 10-Year Treasury Inflation-Indexed (REAL) yield. Gold ~ -real yield.
  * DTWEXBGS — Broad trade-weighted US Dollar index. USD up ~ gold down.

FRED CSV is free and needs no API key. Run this on a machine with internet (like the
MT5 pull) — the sandbox blocks outbound HTTP, so it must run locally:

    .\\.venv\\Scripts\\python.exe scripts\\fetch_fundamentals.py

Then retrain so the fund_* features go live:
    .\\.venv\\Scripts\\python.exe scripts\\train_model.py --primary confluence_ha --timeframe 15m
"""

from __future__ import annotations

import io
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd  # noqa: E402

from backend.data.external_store import ExternalStore  # noqa: E402

_FRED = "https://fred.stlouisfed.org/graph/fredgraph.csv?id={}"
_SERIES = {"DFII10": "real_yield", "DTWEXBGS": "dollar"}


def _fetch(series_id: str) -> pd.DataFrame:
    url = _FRED.format(series_id)
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    raw = urllib.request.urlopen(req, timeout=60).read().decode()
    df = pd.read_csv(io.StringIO(raw))
    df.columns = ["time_utc", series_id]  # FRED: observation_date, <ID>
    df[series_id] = pd.to_numeric(df[series_id], errors="coerce")
    return df.dropna()


def main() -> int:
    frames = []
    for sid in _SERIES:
        try:
            df = _fetch(sid).rename(columns={sid: _SERIES[sid]})
            frames.append(df.set_index("time_utc"))
            print(f"fetched {sid} -> {_SERIES[sid]}: {len(df)} rows ({df['time_utc'].min()}..{df['time_utc'].max()})")
        except Exception as e:  # noqa: BLE001
            print(f"FAILED {sid}: {type(e).__name__}: {str(e)[:100]}")
    if not frames:
        print("no data fetched (check internet / run locally, not in the sandbox)")
        return 1
    merged = pd.concat(frames, axis=1).reset_index()
    merged["time_utc"] = pd.to_datetime(merged["time_utc"], utc=True)
    merged = merged.sort_values("time_utc").ffill()
    path = ExternalStore().merge("fundamentals", merged)
    print(f"\ningested {len(merged)} daily rows -> {path}")
    print("columns:", [c for c in merged.columns if c != "time_utc"])
    print("\nNow retrain to activate fund_* features (train_model.py / continuous_train.py).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
