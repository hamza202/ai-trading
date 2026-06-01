"""Train the meta-model on real stored data and print the honest evaluation.

    .\\.venv\\Scripts\\python.exe scripts\\train_model.py --timeframe 1h --primary breakout --model gbm
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from backend.data.parquet_store import ParquetStore  # noqa: E402
from backend.labeling.triple_barrier import BarrierConfig  # noqa: E402
from backend.models.train import train_meta_model  # noqa: E402
from backend.utils.config import effective_costs, load_config  # noqa: E402
from backend.utils.settings import get_settings  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--timeframe", default="1h")
    ap.add_argument("--primary", default="breakout")  # any kind in primary_events
    ap.add_argument("--model", default="gbm", choices=["gbm", "logistic"])
    ap.add_argument("--threshold", type=float, default=0.55)
    ap.add_argument("--symbol", default=None)
    ap.add_argument("--save", action="store_true")
    args = ap.parse_args()

    cfg, syms = load_config()
    spec = syms.get(args.symbol)
    costs = effective_costs(cfg, spec)
    bars = ParquetStore(cfg.storage.root).read(spec.name, args.timeframe)
    bcfg = BarrierConfig(cfg.labeling.barriers.tp_atr_mult, cfg.labeling.barriers.sl_atr_mult,
                         cfg.labeling.barriers.max_hold_bars)

    bundle, report = train_meta_model(
        bars, spec, costs, primary_kind=args.primary, model=args.model,
        barrier_cfg=bcfg, threshold=args.threshold, atr_lookback=cfg.labeling.vol.lookback,
        timeframe=args.timeframe,
    )
    print(json.dumps({k: v for k, v in report.items() if k not in ("test_raw", "test_calibrated")},
                     indent=2, default=str))
    if "test_calibrated" in report:
        tc, tr = report["test_calibrated"], report["test_raw"]
        print(f"\nTest discrimination AUC: {tc['auc']:.3f}")
        print(f"Brier  raw={tr['brier']:.4f}  calibrated={tc['brier']:.4f}  (lower better)")
        print(f"ECE    raw={tr['ece']:.4f}  calibrated={tc['ece']:.4f}  (lower better)")
        print("Reliability (calibrated): p_mean -> empirical (count)")
        for b in tc["reliability"]:
            print(f"   {b['p_mean']:.2f} -> {b['empirical']:.2f}  (n={b['count']})")
        q = report.get("edge", {}).get("by_quartile", [])
        if q:
            print("\nConfidence quartiles (does higher confidence => better trades?):")
            print("   Q  p_mean  win_rate   n    net/trade")
            for r in q:
                print(f"   {r['quartile']}   {r['p_mean']:.2f}    {r['win_rate']:.2f}   {r['n']:<4d}  {r['net_mean']:8.2f}")
    print(f"\nVERDICT: {report.get('verdict')}")

    if args.save and bundle is not None:
        path = bundle.save(get_settings().model_dir)
        print(f"\nSaved model bundle -> {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
