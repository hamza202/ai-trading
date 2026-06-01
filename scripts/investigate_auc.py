"""Why did purged-CV AUC jump to ~0.70 on the CSV history when MT5 data gave ~0.50, yet
walk-forward net is negative? Either (a) volatility-regime separability that does not hold
out-of-time, (b) an old-era data artifact, or (c) leakage. This script gathers the evidence:

  1. data-quality by era (flat bars / zero-volume / ATR scale 2004-11 vs 11-18 vs 18-24),
  2. purged-CV AUC on FULL history vs RECENT-only (>=2018) — does the AUC collapse?,
  3. top feature importances — is the AUC driven by volatility/regime features?,
  4. per-fold walk-forward net — negative everywhere, or regime-dependent?

Writes a plain-text report (no pipe-buffering surprises)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from backend.features.build import build_features  # noqa: E402
from backend.labeling.meta import build_training_set  # noqa: E402
from backend.labeling.primary import primary_events  # noqa: E402
from backend.labeling.triple_barrier import BarrierConfig  # noqa: E402
from backend.models.train import train_meta_model  # noqa: E402
from backend.research.lockbox import Lockbox  # noqa: E402
from backend.research.loop import _embargo  # noqa: E402
from backend.research.spaces import feature_set  # noqa: E402
from backend.research.walk_forward import walk_forward  # noqa: E402
from backend.data.parquet_store import ParquetStore  # noqa: E402
from backend.utils.config import effective_costs, load_config  # noqa: E402

OUT = Path("docs/reports/auc-investigation-15m.txt")
LINES: list[str] = []


def log(s=""):
    print(s, flush=True)
    LINES.append(str(s))


def main() -> int:
    cfg, syms = load_config("config_hist")
    sym = syms.get(); costs = effective_costs(cfg, sym); al = cfg.labeling.vol.lookback
    store = ParquetStore(cfg.storage.root)
    lb = Lockbox.load_or_create(store, sym.name, timeframes=cfg.timeframes,
                                holdout_months=18,
                                embargo=_embargo(cfg.timeframes, cfg.labeling.barriers.max_hold_bars),
                                root="storage/research_hist")
    bars = lb.research_bars("15m").reset_index(drop=True)
    feats_full = build_features(bars, atr_lookback=al, timeframe="15m")
    log(f"=== 15m research bars: {len(bars):,}  {bars['time_utc'].min()} -> {bars['time_utc'].max()} ===\n")

    # 1) data quality by era
    t = pd.to_datetime(bars["time_utc"], utc=True)
    flat = (bars["high"].to_numpy() == bars["low"].to_numpy())
    zvol = (bars["tick_volume"].to_numpy() == 0)
    from backend.utils.indicators import atr
    a = atr(bars, al).to_numpy(float)
    log("DATA QUALITY by era (flat=high==low, zvol=tick_volume==0, atr=median ATR):")
    for lo, hi in [("2004", "2011"), ("2011", "2018"), ("2018", "2026")]:
        m = (t >= f"{lo}-01-01") & (t < f"{hi}-01-01")
        m = m.to_numpy()
        if m.sum() == 0:
            continue
        log(f"  {lo}-{hi}: n={m.sum():>7d}  flat={flat[m].mean():.3%}  zvol={zvol[m].mean():.3%}  "
            f"median_atr={np.nanmedian(a[m]):.3f}  median_close={np.nanmedian(bars['close'].to_numpy()[m]):.1f}")
    log("")

    feats_set = feature_set("lean+ctx+vwap")

    def auc_for(sub_bars, label):
        _, rep = train_meta_model(
            sub_bars.reset_index(drop=True), sym, costs, primary_kind="confluence",
            barrier_cfg=BarrierConfig(2.0, 1.0, 24), atr_lookback=al, timeframe="15m",
            feature_subset=feats_set, barrier_mode="structure", rr=2.0)
        if rep.get("error"):
            log(f"  {label}: {rep['error']}"); return rep
        cv = rep.get("purged_cv") or {}
        edge = rep.get("edge") or {}
        log(f"  {label}: purged_cv_AUC={cv.get('auc'):.3f}  n_events={rep['n_events']}  "
            f"win_base={rep['win_base_rate']:.3f}  test_cal_ece={(rep.get('test_calibrated') or {}).get('ece')}")
        log(f"      edge: take_all_net={edge.get('take_all',{}).get('net_mean')}  "
            f"model_gated_net={edge.get('model_gated',{}).get('net_mean')}  verdict={rep.get('verdict')}")
        return rep

    # 2) AUC full vs recent-only
    log("PURGED-CV AUC (confluence/15m/structure-RR2):")
    rep_full = auc_for(bars, "FULL 2004-2024")
    recent = bars[(t >= pd.Timestamp("2018-01-01", tz="UTC")).to_numpy()]
    auc_for(recent, "RECENT 2018-2024")
    very_recent = bars[(t >= pd.Timestamp("2021-01-01", tz="UTC")).to_numpy()]
    auc_for(very_recent, "RECENT 2021-2024")
    log("")

    # 3) feature importance (gain) on full history
    try:
        ev = primary_events(bars, feats_full, "confluence")
        ds = build_training_set(bars, feats_full, ev, BarrierConfig(2.0, 1.0, 24),
                                barrier_mode="structure", rr=2.0).sort_values("t_entry")
        X = ds[feats_set]; y = ds["meta_label"].to_numpy(int)
        from lightgbm import LGBMClassifier
        clf = LGBMClassifier(n_estimators=200, num_leaves=15, max_depth=4, min_child_samples=50,
                             subsample=0.8, colsample_bytree=0.8, n_jobs=-1, verbose=-1)
        clf.fit(X, y)
        imp = sorted(zip(feats_set, clf.feature_importances_), key=lambda kv: -kv[1])[:12]
        log("TOP-12 FEATURE IMPORTANCES (gain, full-history meta-label):")
        for name, g in imp:
            log(f"  {name:28s} {int(g)}")
    except Exception as e:  # noqa: BLE001
        log(f"  importance failed: {type(e).__name__}: {e}")
    log("")

    # 4) per-fold walk-forward
    wf = walk_forward(bars, sym, costs, timeframe="15m", primary="confluence",
                      feature_subset=feats_set, barrier_cfg=BarrierConfig(2.0, 1.0, 24),
                      threshold_quantile=0.85, barrier_mode="structure", rr=2.0, atr_lookback=al)
    log(f"WALK-FORWARD (confluence/15m): pooled_net={wf.pooled_net_mean:.1f}  "
        f"folds_positive={wf.frac_folds_positive:.2f}  n_folds={wf.n_folds_used}  n_gated={wf.n_gated}")
    pf = [(f["fold"], round(f["gated_net_mean"], 1), f["n_oos"]) for f in (wf.per_fold or [])]
    log(f"  per-fold (fold, gated_net_mean, n_oos): {pf}")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("\n".join(LINES), encoding="utf-8")
    log(f"\nwrote -> {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
