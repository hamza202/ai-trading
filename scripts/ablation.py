"""Grouped OOS ablation (Phase 5): does each fusion engine earn its place?

For each configuration we retrain the meta-model with a feature subset and read the
PURGED-CV out-of-sample AUC (discrimination) and the honest edge verdict. The delta
vs the full set is the engine's OOS contribution. Per the feature-contract, engines
that do not improve OOS are candidates to drop — that is the system working.

    .\\.venv\\Scripts\\python.exe scripts\\ablation.py --timeframe 1h
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from backend.data.parquet_store import ParquetStore  # noqa: E402
from backend.features.registry import feature_columns  # noqa: E402
from backend.labeling.triple_barrier import BarrierConfig  # noqa: E402
from backend.models.train import train_meta_model  # noqa: E402
from backend.utils.config import effective_costs, load_config  # noqa: E402

GROUPS = {
    "trend": lambda c: c.startswith("trend_"),
    "momentum": lambda c: c.startswith("mom_"),
    "volatility": lambda c: c.startswith("volx_"),
    "price_action": lambda c: c.startswith("pa_"),
    "smc_extra": lambda c: c in {"smc_equal_highs", "smc_equal_lows", "liq_fake_breakout"},
    "mtf": lambda c: c.startswith("htf_"),
}


def _fusion(c: str) -> bool:
    return any(f(c) for f in GROUPS.values())


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--timeframe", default="1h")
    ap.add_argument("--primary", default="breakout")
    args = ap.parse_args()

    cfg, syms = load_config()
    spec = syms.get()
    costs = effective_costs(cfg, spec)
    bars = ParquetStore(cfg.storage.root).read(spec.name, args.timeframe)
    bcfg = BarrierConfig(cfg.labeling.barriers.tp_atr_mult, cfg.labeling.barriers.sl_atr_mult,
                         cfg.labeling.barriers.max_hold_bars)
    allcols = feature_columns()

    configs: dict[str, list[str]] = {
        "full": allcols,
        "legacy_only": [c for c in allcols if not _fusion(c)],
    }
    for g, pred in GROUPS.items():
        configs[f"full_minus_{g}"] = [c for c in allcols if not pred(c)]
        configs[f"only_{g}"] = [c for c in allcols if (not _fusion(c)) or pred(c)]

    rows = []
    for name, cols in configs.items():
        _, rep = train_meta_model(
            bars, spec, costs, primary_kind=args.primary, model="gbm", barrier_cfg=bcfg,
            threshold=0.55, atr_lookback=cfg.labeling.vol.lookback, timeframe=args.timeframe,
            feature_subset=cols,
        )
        cv = rep.get("purged_cv", {})
        rows.append({
            "config": name, "n_features": len(cols), "n_events": rep.get("n_events"),
            "cv_auc": round(cv.get("auc", float("nan")), 4),
            "test_auc": round(rep.get("test_calibrated", {}).get("auc", float("nan")), 4),
            "verdict": rep.get("verdict", "")[:40],
        })

    full_auc = next((r["cv_auc"] for r in rows if r["config"] == "full"), float("nan"))
    print(f"\n{'config':22s} {'#feat':>5s} {'cv_auc':>7s} {'test_auc':>8s}  delta_vs_full  verdict")
    for r in rows:
        d = round(r["cv_auc"] - full_auc, 4) if r["config"].startswith("full_minus_") else None
        ds = f"{d:+.4f}" if d is not None else "   -   "
        print(f"{r['config']:22s} {r['n_features']:5d} {r['cv_auc']:7.4f} {r['test_auc']:8.4f}  {ds:>12s}  {r['verdict']}")
    print("\nNOTE: full_minus_X delta < 0 means dropping X HURTS OOS AUC (X contributes).")
    print(json.dumps(rows, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
