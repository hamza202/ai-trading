"""Fast, honest OOS read on the isolated CSV history: for each candidate spec, run the
SAME machinery the gate uses — purged-CV AUC (Stage A), walk-forward net/fold-robustness
(Stage B), and a one-shot lockbox holdout — and print the verdict. This is a quick screen,
NOT a promotion: it omits the cumulative DSR/PBO deflation (that needs the full loop). Use
it to decide which configs are worth the heavy formal loop.

    .\\.venv\\Scripts\\python.exe scripts\\quick_eval_hist.py --tf 15m
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from backend.models.train import train_meta_model  # noqa: E402
from backend.research.lockbox import Lockbox  # noqa: E402
from backend.research.loop import _embargo  # noqa: E402
from backend.research.spaces import ResearchSpec  # noqa: E402
from backend.research.walk_forward import walk_forward  # noqa: E402
from backend.data.parquet_store import ParquetStore  # noqa: E402
from backend.utils.config import effective_costs, load_config  # noqa: E402

# A small, promising candidate set (kept bounded). All structure-stop RR2 unless noted.
def _candidates(tf: str) -> list[ResearchSpec]:
    mk = lambda **kw: ResearchSpec(timeframe=tf, tp=2.0, sl=1.0, max_hold=24,
                                   threshold_quantile=0.85, barrier_mode="structure", rr=2.0, **kw)
    return [
        mk(primary="confluence_ha", feature_set_name="lean+ctx+vwap"),
        mk(primary="confluence_ha", feature_set_name="lean+ctx+vwap", ha_confirm=True),
        mk(primary="confluence", feature_set_name="lean+ctx+vwap"),
        mk(primary="synth", feature_set_name="lean+ctx+vwap"),
        mk(primary="breakout", feature_set_name="lean"),
    ]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tf", default="15m")
    ap.add_argument("--holdout-months", type=int, default=18)
    ap.add_argument("--root", default="storage/research_hist")
    ap.add_argument("--config-dir", default="config_hist")
    args = ap.parse_args()

    cfg, syms = load_config(args.config_dir)
    sym = syms.get(); costs = effective_costs(cfg, sym); al = cfg.labeling.vol.lookback
    store = ParquetStore(cfg.storage.root)
    lb = Lockbox.load_or_create(store, sym.name, timeframes=cfg.timeframes,
                                holdout_months=args.holdout_months,
                                embargo=_embargo(cfg.timeframes, cfg.labeling.barriers.max_hold_bars),
                                root=args.root)
    bars = lb.research_bars(args.tf)
    print(f"split={lb.split_ts.date()} | research={len(bars):,} bars (lockbox reserved for the formal loop)\n")
    print(f"{'config':54s} {'AUC':>5s} {'wf_net':>7s} {'folds+':>6s} {'n_gated':>7s}  verdict")

    for spec in _candidates(args.tf):
        try:
            _, rep = train_meta_model(
                bars, sym, costs, primary_kind=spec.primary, model=spec.model,
                barrier_cfg=spec.barrier_cfg(), atr_lookback=al, timeframe=spec.timeframe,
                feature_subset=spec.features(), event_filter=spec.event_filter(),
                barrier_mode=spec.barrier_mode, rr=spec.rr, primary_kwargs=spec.primary_kwargs())
            if rep.get("error"):
                print(f"{spec.label()[:52]:52s}  {rep['error']}"); continue
            auc = (rep.get("purged_cv") or {}).get("auc", float("nan"))
            wf = walk_forward(bars, sym, costs, timeframe=spec.timeframe, primary=spec.primary,
                              feature_subset=spec.features(), barrier_cfg=spec.barrier_cfg(),
                              threshold_quantile=spec.threshold_quantile, model=spec.model,
                              calib_method=spec.calib_method, atr_lookback=al,
                              event_kwargs=spec.primary_kwargs(), event_filter=spec.event_filter(),
                              barrier_mode=spec.barrier_mode, rr=spec.rr)
            ok = (wf.has_trades and wf.pooled_net_mean > 0 and wf.frac_folds_positive >= 0.66
                  and wf.n_gated >= 50 and (auc == auc and auc >= 0.53))
            verdict = "PROMISING -> run full loop" if ok else "no OOS edge"
            print(f"{spec.label()[:54]:54s} {auc:5.3f} {wf.pooled_net_mean:7.1f} "
                  f"{wf.frac_folds_positive:6.2f} {wf.n_gated:7d}  {verdict}")
        except Exception as e:  # noqa: BLE001
            print(f"{spec.label()[:52]:52s}  ERROR {type(e).__name__}: {str(e)[:50]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
