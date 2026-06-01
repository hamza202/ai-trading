"""Ingest an economic-calendar CSV into the external store so macro features go live.

CSV must have columns: time_utc (ISO, UTC), impact (high|medium|low), and optionally
event/actual/forecast/previous (stored but NOT used as features yet — outcome fields
would need lagging to their release bar before becoming causal features).

    .\\.venv\\Scripts\\python.exe scripts\\ingest_macro.py path\\to\\calendar.csv

Where to get the data (free / public):
  * Economic calendar: ForexFactory / Investing.com calendar exports, or an API like
    Trading Economics / Finnhub (high-impact USD + gold-relevant events).
  * Save as CSV with the columns above (UTC times), then run this.
After ingesting, retrain:  scripts\\train_model.py --primary confluence_ha --timeframe 15m
and the macro_* features become informative instead of neutral sentinels.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd  # noqa: E402

from backend.data.external_store import ExternalStore  # noqa: E402


def main() -> int:
    if len(sys.argv) < 2:
        print(__doc__)
        return 2
    csv = Path(sys.argv[1])
    name = sys.argv[2] if len(sys.argv) > 2 else "calendar"
    df = pd.read_csv(csv)
    if "time_utc" not in df.columns:
        print("ERROR: CSV must have a 'time_utc' column (ISO UTC).")
        return 1
    store = ExternalStore()
    path = store.merge(name, df)
    out = store.read(name)
    print(f"ingested {len(df)} rows into {path}")
    print(f"store now has {len(out)} rows  ({out['time_utc'].min()} -> {out['time_utc'].max()})")
    if "impact" in out.columns:
        print("by impact:", out["impact"].astype(str).str.lower().value_counts().to_dict())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
