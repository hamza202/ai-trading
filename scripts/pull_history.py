"""CLI: pull real XAUUSD history from the live MT5 terminal into the Parquet store.

Usage (from repo root, with the venv python and a running MT5 terminal):
    .\\.venv\\Scripts\\python.exe scripts\\pull_history.py --count 50000

Read-only: this only reads bars; it never touches orders or positions.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from backend.data.ingest import ingest_symbol  # noqa: E402
from backend.data.parquet_store import ParquetStore  # noqa: E402
from backend.utils.config import load_config  # noqa: E402
from backend.utils.logging import get_logger  # noqa: E402
from bridge.mt5_bridge import Mt5Bridge  # noqa: E402

log = get_logger("pull")


def main() -> int:
    ap = argparse.ArgumentParser(description="Pull XAUUSD history from MT5 into Parquet.")
    ap.add_argument("--count", type=int, default=50_000, help="bars per timeframe")
    ap.add_argument("--symbol", default=None, help="symbol key in symbols.yaml (default: configured)")
    ap.add_argument("--timeframes", nargs="*", default=None, help="subset of timeframes")
    ap.add_argument("--config", default="config")
    args = ap.parse_args()

    cfg, syms = load_config(args.config)
    store = ParquetStore(cfg.storage.root)

    with Mt5Bridge() as bridge:
        results = ingest_symbol(
            bridge, store, cfg, syms,
            symbol_key=args.symbol, count=args.count, timeframes=args.timeframes,
        )

    print("\n=== Ingest summary ===")
    for r in results:
        first = r.report  # noqa: F841
        print(f"  {r.symbol:12s} {r.timeframe:4s}  bars={r.n_bars:<8d}  {r.report.summary()}")
        print(f"               -> {r.path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
