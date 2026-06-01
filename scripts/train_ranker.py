"""Train + OOS-test the E[net_R] ranker (Phase 2) on research data, and report the honest
verdict. The ranker predicts realized R per trade so the engine can take only the top slice
by expected value — but ONLY if it proves OOS discrimination. On OHLCV alone this most
likely reports NO RANKING EDGE (direction/magnitude unpredictable, AUC~0.5); it gets a real
chance only once fundamental/macro features are ingested (Phase 0).

    .\\.venv\\Scripts\\python.exe scripts\\train_ranker.py --timeframe 15m --primary confluence_ha
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from backend.data.parquet_store import ParquetStore  # noqa: E402
from backend.labeling.triple_barrier import BarrierConfig  # noqa: E402
from backend.models.ranker import train_ranker_model  # noqa: E402
from backend.research.lockbox import Lockbox  # noqa: E402
from backend.research.spaces import feature_set  # noqa: E402
from backend.utils.config import effective_costs, load_config  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--timeframe", default="15m")
    ap.add_argument("--primary", default="confluence_ha")
    ap.add_argument("--features", default="lean+ctx+vwap")
    ap.add_argument("--barrier", default="structure", choices=["atr", "structure", "event"])
    ap.add_argument("--rr", type=float, default=2.0)
    ap.add_argument("--model", default="gbm")
    ap.add_argument("--root", default="storage/research_lowtf")
    args = ap.parse_args()

    cfg, syms = load_config()
    spec_sym = syms.get()
    costs = effective_costs(cfg, spec_sym)
    store = ParquetStore(cfg.storage.root)
    lb = Lockbox.load_or_create(store, spec_sym.name, timeframes=cfg.timeframes, root=args.root)
    bars = lb.research_bars(args.timeframe)  # research only — never the holdout

    model, rep = train_ranker_model(
        bars, spec_sym, costs, primary_kind=args.primary, model=args.model,
        barrier_cfg=BarrierConfig(2.0, 1.0, 24), barrier_mode=args.barrier, rr=args.rr,
        timeframe=args.timeframe, feature_subset=feature_set(args.features),
        atr_lookback=cfg.labeling.vol.lookback,
    )
    print(f"\n=== RANKER: {args.primary}/{args.timeframe}/{args.features} ===")
    print(json.dumps(rep, indent=2, ensure_ascii=False, default=float))
    print("\nVERDICT:", rep.get("verdict", rep.get("error")))
    print("deployable:", model is not None)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
