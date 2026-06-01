"""Ingest external XAUUSD OHLCV CSVs (epoch-ms bid data) into an ISOLATED Parquet store.

The user supplied deep gold history (1m/5m/15m, ~2004->2026) as `timestamp,open,high,
low,close,volume` with epoch-millisecond timestamps and NO recorded spread (bid-only).
This script maps it to the canonical schema and writes it under a SEPARATE store root +
symbol so it never touches the live XAUUSD.s data (which is read-only, real money).

Spread: the source has none, so we stamp a fixed, conservative gold spread (points) on
every bar; the matching config_hist sets use_recorded_spread=false so costs are charged
honestly off that fixed value + slippage.

    .\\.venv\\Scripts\\python.exe scripts\\ingest_csv_history.py --tf 15m 5m
    .\\.venv\\Scripts\\python.exe scripts\\ingest_csv_history.py --tf 1m   # big: ~5.7M rows
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from backend.data.parquet_store import ParquetStore  # noqa: E402

_FILES = {"1m": "xauusd-m1-bid.csv", "5m": "xauusd-m5-bid.csv", "15m": "xauusd-m15-bid.csv"}


def _load_canonical(csv_path: Path, spread_points: int) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    df.columns = [c.strip().lower() for c in df.columns]
    t = pd.to_datetime(df["timestamp"].astype("int64"), unit="ms", utc=True)
    o = df["open"].astype("float64"); h = df["high"].astype("float64")
    lo = df["low"].astype("float64"); c = df["close"].astype("float64")
    # Repair rare OHLC glitches so high/low truly bound open/close (schema requires it).
    high = np.maximum.reduce([h.to_numpy(), o.to_numpy(), c.to_numpy()])
    low = np.minimum.reduce([lo.to_numpy(), o.to_numpy(), c.to_numpy()])
    # tick_volume is not real volume (doctrine) — scale the tiny lot-floats to a non-zero int.
    tv = (df["volume"].astype("float64") * 1e5).round().clip(lower=0).astype("int64")
    out = pd.DataFrame({
        "time_utc": t, "open": o, "high": high, "low": low, "close": c,
        "tick_volume": tv,
        "spread_points": np.full(len(df), int(spread_points), dtype="int64"),
        "real_volume": np.zeros(len(df), dtype="int64"),
    })
    # ascending + unique time (the schema enforces this; raw feeds can have dup/disordered ticks)
    out = out.sort_values("time_utc").drop_duplicates("time_utc", keep="last").reset_index(drop=True)
    # positive prices only
    out = out[(out[["open", "high", "low", "close"]] > 0).all(axis=1)].reset_index(drop=True)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tf", nargs="+", default=["15m", "5m"], choices=list(_FILES))
    ap.add_argument("--src", default="backend/data/xau")
    ap.add_argument("--root", default="storage_hist")
    ap.add_argument("--symbol", default="XAUUSD_HIST")
    ap.add_argument("--spread", type=int, default=20, help="fixed spread in points (gold ~20=$0.20)")
    args = ap.parse_args()

    store = ParquetStore(args.root)
    src = Path(args.src)
    for tf in args.tf:
        csv = src / _FILES[tf]
        if not csv.exists():
            print(f"SKIP {tf}: {csv} not found"); continue
        print(f"reading {tf}: {csv} ...", flush=True)
        df = _load_canonical(csv, args.spread)
        path = store.write(args.symbol, tf, df)
        print(f"  wrote {len(df):,} bars  {df['time_utc'].min()} -> {df['time_utc'].max()}")
        print(f"  -> {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
