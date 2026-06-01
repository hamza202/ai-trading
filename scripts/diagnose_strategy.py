"""Why did a strategy lose? Run the trade post-mortem analyzer on the research data.

    .\\.venv\\Scripts\\python.exe scripts\\diagnose_strategy.py --tf 5m --primary confluence \\
        --barrier structure --rr 2 --features lean+ctx

Prints outcome mix, cost-vs-move ratio, MFE/MAE of winners/losers, breakeven gap, and a
plain-language diagnosis of the dominant failure mode.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from backend.data.parquet_store import ParquetStore  # noqa: E402
from backend.research.diagnostics import analyze_strategy  # noqa: E402
from backend.research.lockbox import Lockbox  # noqa: E402
from backend.research.spaces import ResearchSpec  # noqa: E402
from backend.utils.config import effective_costs, load_config  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tf", default="5m")
    ap.add_argument("--primary", default="confluence")
    ap.add_argument("--features", default="lean+ctx")
    ap.add_argument("--barrier", default="structure", choices=["atr", "structure", "event"])
    ap.add_argument("--rr", type=float, default=2.0)
    ap.add_argument("--tp", type=float, default=2.0)
    ap.add_argument("--sl", type=float, default=1.0)
    ap.add_argument("--max-hold", type=int, default=24)
    ap.add_argument("--htf-align", action="store_true")
    ap.add_argument("--root", default="storage/research_lowtf")
    args = ap.parse_args()

    cfg, syms = load_config()
    spec_sym = syms.get()
    costs = effective_costs(cfg, spec_sym)
    store = ParquetStore(cfg.storage.root)
    # analyze on research data only (never the holdout)
    lb = Lockbox.load_or_create(store, spec_sym.name, timeframes=cfg.timeframes, root=args.root)
    bars = lb.research_bars(args.tf)

    spec = ResearchSpec(
        timeframe=args.tf, primary=args.primary, feature_set_name=args.features,
        tp=args.tp, sl=args.sl, max_hold=args.max_hold, threshold_quantile=0.85,
        barrier_mode=args.barrier, rr=args.rr, require_htf_align=args.htf_align,
    )
    rep = analyze_strategy(bars, spec, costs, spec_sym,
                           atr_lookback=cfg.labeling.vol.lookback, max_hold=args.max_hold)
    print(f"\n=== LOSS POST-MORTEM: {spec.label()} ===")
    print(json.dumps(rep, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
