"""Honest automated edge-research loop (CLI).

Runs a bounded, multi-criteria search for a robust net-of-cost out-of-sample edge,
deflated for multiple testing (DSR/PBO) and confirmed once against a lockbox holdout the
search never sees. Ends in either an EDGE_CONFIRMED report or an honest NO_EDGE report.

    .\\.venv\\Scripts\\python.exe scripts\\auto_research.py [--max-rounds N] [--max-trials M]

Round 1 is the unfiltered baseline across 4h/1h/15m; expect mostly rejections and very
possibly an honest NO-EDGE result. Later rounds widen the hypothesis space.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from backend.research.loop import run_research_loop  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-rounds", type=int, default=1)
    ap.add_argument("--rounds", type=str, default=None,
                    help="comma-separated explicit rounds, e.g. '2' or '2,3' (overrides --max-rounds)")
    ap.add_argument("--max-trials", type=int, default=4000)
    ap.add_argument("--holdout-months", type=int, default=18)
    ap.add_argument("--root", default="storage/research")
    ap.add_argument("--config-dir", default="config",
                    help="config directory (use 'config_hist' for the isolated CSV dataset)")
    args = ap.parse_args()

    rounds = [int(x) for x in args.rounds.split(",")] if args.rounds else None
    report = run_research_loop(
        max_rounds=args.max_rounds, rounds=rounds, max_trials=args.max_trials,
        holdout_months=args.holdout_months, root=args.root, config_dir=args.config_dir,
    )
    print("\n" + report.render())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
