"""Confirm-or-kill the 4h/lean/breakout lead on the FULL sample (not the 86-bar
holdout). We pool purged-K-fold out-of-fold predictions over ALL events, then read
the win-rate + gross expectancy (R) by confidence decile. If the top deciles hold a
high win rate OOS at a usable trade count, selectivity is a real lever; if it
collapses at scale, the single-fold result was noise.

Honest guards: out-of-fold predictions only (no train/test leakage), purging+embargo
between folds, and we report the trade COUNT per bucket so thin buckets are visible.
GROSS R = win? +tp/sl : -1 (the 3:1 barrier); costs are not added here — this is a
selectivity/discrimination check, the cost-aware test stays in train_meta_model.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from sklearn.base import clone

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from backend.data.parquet_store import ParquetStore  # noqa: E402
from backend.features.build import build_features  # noqa: E402
from backend.features.registry import feature_columns  # noqa: E402
from backend.labeling.meta import build_training_set  # noqa: E402
from backend.labeling.primary import primary_events  # noqa: E402
from backend.labeling.triple_barrier import BarrierConfig  # noqa: E402
from backend.models.calibrate import proba  # noqa: E402
from backend.models.pipeline import make_estimator  # noqa: E402
from backend.utils.config import load_config  # noqa: E402
from backend.validation.metrics import auc  # noqa: E402
from backend.validation.purged_cv import purged_kfold_splits  # noqa: E402


def main() -> int:
    cfg, syms = load_config()
    spec = syms.get()
    ALL = feature_columns()

    def isp(c, *p):
        return any(c.startswith(x) for x in p)
    legacy = [c for c in ALL if not (isp(c, "trend_", "mom_", "volx_", "pa_", "htf_")
                                     or c in {"smc_equal_highs", "smc_equal_lows", "liq_fake_breakout"})]
    mom = [c for c in ALL if c.startswith("mom_")]
    mtf = [c for c in ALL if c.startswith("htf_")]
    lean = legacy + mom + mtf + ["smc_equal_highs", "smc_equal_lows", "liq_fake_breakout"]

    tf = "4h"
    al = cfg.labeling.vol.lookback
    bars = ParquetStore(cfg.storage.root).read(spec.name, tf).reset_index(drop=True)
    feats = build_features(bars, atr_lookback=al, timeframe=tf)
    cfgb = BarrierConfig(cfg.labeling.barriers.tp_atr_mult, cfg.labeling.barriers.sl_atr_mult,
                         cfg.labeling.barriers.max_hold_bars)
    ev = primary_events(bars, feats, "breakout")
    ds = build_training_set(bars, feats, ev, cfgb, atr_lookback=al).sort_values("t_entry").reset_index(drop=True)
    X, y, w = ds[lean], ds["meta_label"].to_numpy(int), ds["sample_weight"].to_numpy(float)
    t_entry, t_touch = ds["t_entry"].to_numpy(), ds["t_touch"].to_numpy()
    rr = cfgb.tp_atr_mult / cfgb.sl_atr_mult  # gross win multiple (3:1 -> 3)

    # Pool out-of-fold predictions over ALL events.
    oof = np.full(len(ds), np.nan)
    for trn, te in purged_kfold_splits(t_entry, t_touch, n_splits=6, embargo_frac=50 / len(ds)):
        if len(np.unique(y[trn])) < 2:
            continue
        est = make_estimator("gbm")
        from sklearn.pipeline import Pipeline
        est = clone(est)
        if isinstance(est, Pipeline):
            est.fit(X.iloc[trn], y[trn], clf__sample_weight=w[trn])
        else:
            est.fit(X.iloc[trn], y[trn], sample_weight=w[trn])
        oof[te] = proba(est, X.iloc[te])

    m = np.isfinite(oof)
    p, yy = oof[m], y[m]
    print(f"{tf}/lean/breakout  pooled OOF events={m.sum()}  base_win={yy.mean():.3f}  OOS AUC={auc(yy,p):.3f}")

    # Win-rate + gross expectancy (R) by confidence DECILE on pooled OOS.
    order = np.argsort(p)
    deciles = np.array_split(order, 10)
    print(f"\ndecile  p_mean  win_rate    n   grossR/trade   (R = win?+{rr:.0f} : -1)")
    for i, idx in enumerate(deciles, 1):
        wr = yy[idx].mean()
        exp_r = wr * rr - (1 - wr) * 1.0
        print(f"  D{i:<2d}   {p[idx].mean():.3f}   {wr:.3f}   {len(idx):4d}    {exp_r:+.2f}")

    # Top-K% selectivity summary.
    for q in (0.9, 0.8, 0.75):
        thr = np.quantile(p, q)
        sel = p >= thr
        wr = yy[sel].mean()
        exp_r = wr * rr - (1 - wr)
        print(f"\ntop {int((1-q)*100)}% (p>={thr:.3f}): n={sel.sum()}  win={wr:.3f}  grossR/trade={exp_r:+.2f}")
    print("\nNOTE: gross of costs; a real verdict needs the cost-aware test + out-of-period confirmation.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
