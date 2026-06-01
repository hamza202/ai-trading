"""Pull DEEP 1m/5m/15m history from MT5 by paginating backward through date ranges.

``copy_rates_from_pos`` (used by the normal pull) caps the count and errors on large
requests. This script uses ``copy_rates_range`` window-by-window going back in time until
the broker stops returning data (its earliest available history), then normalizes and
merges everything into the Parquet store. Finally it reports whether the fast timeframes
now extend before the lockbox split (i.e. became researchable).

    .\\.venv\\Scripts\\python.exe scripts\\pull_low_tf.py

Requires a running, logged-in MT5 terminal (Windows). Read-only: bars only, never orders.
Broker caveat: 1m depth is often capped at months; 5m/15m usually reach further back.
"""

from __future__ import annotations

import argparse
import sys
from datetime import datetime, timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd  # noqa: E402

from backend.data.ingest import raw_to_canonical  # noqa: E402
from backend.data.parquet_store import ParquetStore  # noqa: E402
from backend.data.validator import validate  # noqa: E402
from backend.utils.config import load_config  # noqa: E402
from bridge.mt5_bridge import Mt5Bridge  # noqa: E402

_LOCKBOX = Path("storage/research/lockbox.json")
# Window size per timeframe (days per copy_rates_range call) — bounds each request.
_WINDOW_DAYS = {"1m": 60, "5m": 120, "15m": 730}
_FLOOR = datetime(2008, 1, 1)
_MAX_EMPTY = 3  # consecutive empty windows past real data => broker history exhausted


def _split_ts():
    if not _LOCKBOX.exists():
        return None
    import json
    return pd.Timestamp(json.loads(_LOCKBOX.read_text(encoding="utf-8"))["split_ts"])


def main() -> int:
    ap = argparse.ArgumentParser(description="Pull deep 1m/5m/15m history via date-range pagination.")
    ap.add_argument("--timeframes", nargs="*", default=["1m", "5m", "15m"])
    ap.add_argument("--symbol", default=None)
    ap.add_argument("--config", default="config")
    args = ap.parse_args()

    cfg, syms = load_config(args.config)
    spec = syms.get(args.symbol)
    store = ParquetStore(cfg.storage.root)

    with Mt5Bridge() as bridge:
        resolved = bridge.resolve_symbol(spec.name, spec.discovery_patterns)
        offset = (bridge.server_offset_hours(resolved) if cfg.time.policy == "auto"
                  else cfg.time.server_utc_offset_hours)
        server_now = datetime.utcnow() + timedelta(hours=offset)

        summary = []
        for tf in args.timeframes:
            win = timedelta(days=_WINDOW_DAYS.get(tf, 365))
            end = server_now + timedelta(days=1)
            chunks, empties, calls = [], 0, 0
            while end > _FLOOR:
                start = end - win
                try:
                    raw = bridge.fetch_range(resolved, tf, start, end)
                except Exception as e:  # noqa: BLE001
                    print(f"  {tf}: window {start.date()}..{end.date()} error: {e}")
                    raw = pd.DataFrame()
                calls += 1
                if len(raw):
                    chunks.append(raw)
                    empties = 0
                else:
                    empties += 1
                    if chunks and empties >= _MAX_EMPTY:
                        break
                end = start
            if not chunks:
                print(f"  {tf}: broker returned no history")
                continue
            raw_all = (pd.concat(chunks, ignore_index=True)
                       .drop_duplicates(subset="time").sort_values("time").reset_index(drop=True))
            canon = raw_to_canonical(raw_all, cfg, offset_hours=offset)
            clean, report = validate(canon, tf, max_gap_multiple=cfg.validation.max_gap_multiple,
                                     drop_duplicates=cfg.validation.drop_duplicates)
            store.merge(resolved, tf, clean)
            df = store.read(resolved, tf)
            summary.append((tf, len(df), df["time_utc"].min(), df["time_utc"].max(), calls))
            print(f"  {tf}: pulled {len(raw_all):,} raw in {calls} windows -> store now {len(df):,} bars")

    split = _split_ts()
    print("\n=== Result ===")
    for tf, n, lo, hi, calls in summary:
        line = f"  {tf}: {n:,} bars  ({lo.date()} -> {hi.date()})"
        if split is not None:
            store2 = ParquetStore(cfg.storage.root)
            pre = int((store2.read(spec.name, tf)["time_utc"] < split).sum())
            line += f"  | pre-lockbox({split.date()}): {pre:,} " + \
                    ("-> RESEARCHABLE" if pre >= 5000 else "-> still too short")
        print(line)
    if split is not None and summary:
        print("\nIf fast timeframes are now researchable, delete storage/research/lockbox.json")
        print("(safe — no lockbox confirmation has been used) to recompute the split over the")
        print("richer data, then run:  python scripts/auto_research.py --rounds 3")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
