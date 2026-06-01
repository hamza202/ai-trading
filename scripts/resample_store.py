"""Derive higher-timeframe canonical bars from a stored lower timeframe.

PROVENANCE (honest): the project's native MT5 bridge is Windows-only and the local
store currently holds only 15m XAUUSD.s history. To validate the swing-first horizon
(1h / 4h) under the backtest protocol, we derive 1h and 4h bars by aggregating the
15m series. These are NOT native broker 1h/4h pulls; spread is approximated as the
mean recorded 15m spread within each window. Aggregation is standard (label/closed =
'left', so ``time_utc`` stays the bar's OPEN time, matching the 15m convention).

    .\\.venv\\Scripts\\python.exe scripts\\resample_store.py --from 15m --to 1h 4h
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from backend.data.parquet_store import ParquetStore  # noqa: E402
from backend.data.timeutils import TIMEFRAME_MINUTES  # noqa: E402
from backend.utils.config import load_config  # noqa: E402


def resample_bars(df: pd.DataFrame, minutes: int) -> pd.DataFrame:
    """Aggregate canonical bars to ``minutes`` (label/closed='left' = open-time)."""
    s = df.copy()
    s["time_utc"] = pd.to_datetime(s["time_utc"], utc=True)
    s = s.set_index("time_utc").sort_index()
    rule = f"{minutes}min"
    agg = s.resample(rule, label="left", closed="left").agg(
        open=("open", "first"),
        high=("high", "max"),
        low=("low", "min"),
        close=("close", "last"),
        tick_volume=("tick_volume", "sum"),
        spread_points=("spread_points", "mean"),
        real_volume=("real_volume", "sum"),
    ).dropna(subset=["open", "high", "low", "close"])
    agg["spread_points"] = agg["spread_points"].round().astype("int64")
    agg["tick_volume"] = agg["tick_volume"].astype("int64")
    agg["real_volume"] = agg["real_volume"].astype("int64")
    return agg.reset_index()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--from", dest="src", default="15m")
    ap.add_argument("--to", dest="dst", nargs="+", default=["1h", "4h"])
    ap.add_argument("--symbol", default=None)
    args = ap.parse_args()

    cfg, syms = load_config()
    spec = syms.get(args.symbol)
    store = ParquetStore(cfg.storage.root)
    src = store.read(spec.name, args.src)
    print(f"source {spec.name}:{args.src} -> {len(src)} bars "
          f"[{src['time_utc'].min()} .. {src['time_utc'].max()}]")

    for tf in args.dst:
        out = resample_bars(src, TIMEFRAME_MINUTES[tf])
        path = store.write(spec.name, tf, out)
        print(f"  wrote {tf}: {len(out)} bars -> {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
