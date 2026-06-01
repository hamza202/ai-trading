"""Decisive OOS test of the AI SL/TP-sizing model: train on research, test on the
UNSEEN lockbox holdout. Does 'AI sizes the stop/target from predicted excursion' beat
fixed-ATR levels on truly out-of-sample data — or was the +net just in-sample?

    .\\.venv\\Scripts\\python.exe scripts\\validate_levels.py --timeframe 15m --primary confluence_ha
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import r2_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from backend.backtest.costs import CostModel  # noqa: E402
from backend.backtest.engine import Backtester  # noqa: E402
from backend.data.parquet_store import ParquetStore  # noqa: E402
from backend.models.levels import levels_wf_verdict  # noqa: E402
from backend.features.build import build_features  # noqa: E402
from backend.features.registry import feature_columns  # noqa: E402
from backend.labeling.primary import primary_events  # noqa: E402
from backend.utils.config import effective_costs, load_config  # noqa: E402
from backend.utils.indicators import atr  # noqa: E402


def _regressor():
    from lightgbm import LGBMRegressor
    return LGBMRegressor(n_estimators=300, learning_rate=0.03, num_leaves=15, max_depth=4,
                         min_child_samples=50, subsample=0.8, colsample_bytree=0.8, n_jobs=-1, verbose=-1)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--timeframe", default="15m")
    ap.add_argument("--primary", default="confluence_ha")
    ap.add_argument("--horizon", type=int, default=24)
    ap.add_argument("--root", default="storage/research_lowtf")
    args = ap.parse_args()
    H = args.horizon

    cfg, syms = load_config()
    spec = syms.get(); costs = effective_costs(cfg, spec); al = cfg.labeling.vol.lookback
    split = pd.Timestamp(json.loads((Path(args.root) / "lockbox.json").read_text())["split_ts"])
    bars = ParquetStore(cfg.storage.root).read(spec.name, args.timeframe).reset_index(drop=True)
    feats = build_features(bars, atr_lookback=al, timeframe=args.timeframe)
    a = atr(bars, al).to_numpy(float)
    high = bars["high"].to_numpy(float); low = bars["low"].to_numpy(float); close = bars["close"].to_numpy(float)
    tutc = pd.to_datetime(bars["time_utc"], utc=True).dt.tz_localize(None).to_numpy()
    n = len(bars); cols = feature_columns()

    ev = primary_events(bars, feats, args.primary)
    ev = ev[(ev["entry_idx"] >= 1) & (ev["entry_idx"] < n - H)]
    rows = []
    for r in ev.itertuples():
        ei, side = int(r.entry_idx), int(r.side); vol = a[ei]
        if not (np.isfinite(vol) and vol > 0):
            continue
        seg = slice(ei + 1, ei + H + 1); entry = close[ei]
        if side > 0:
            mfe = (high[seg].max() - entry) / vol; mae = (entry - low[seg].min()) / vol
        else:
            mfe = (entry - low[seg].min()) / vol; mae = (high[seg].max() - entry) / vol
        rows.append((ei, side, max(mfe, 0.0), max(mae, 0.0)))
    ds = pd.DataFrame(rows, columns=["entry_idx", "side", "mfe_R", "mae_R"])
    X = feats.iloc[ds["entry_idx"].to_numpy(int)][cols].reset_index(drop=True)
    keep = X.dropna().index
    ds, X = ds.iloc[keep].reset_index(drop=True), X.iloc[keep].reset_index(drop=True)

    et = tutc[ds["entry_idx"].to_numpy(int)]
    split_np = np.datetime64(split.tz_convert("UTC").tz_localize(None))  # match naive UTC array
    is_res = et < split_np
    is_hold = ~is_res
    print(f"{args.primary}/{args.timeframe}: research={int(is_res.sum())} events | "
          f"HOLDOUT={int(is_hold.sum())} events (split {split.date()})")
    if is_hold.sum() < 40 or is_res.sum() < 200:
        print("insufficient events for a holdout test"); return 0

    mf = clone(_regressor()).fit(X[is_res], ds["mfe_R"].to_numpy()[is_res])
    ma = clone(_regressor()).fit(X[is_res], ds["mae_R"].to_numpy()[is_res])
    p_mfe = mf.predict(X[is_hold]); p_mae = ma.predict(X[is_hold])
    print(f"HOLDOUT R^2  MFE={r2_score(ds['mfe_R'].to_numpy()[is_hold], p_mfe):.3f}  "
          f"MAE={r2_score(ds['mae_R'].to_numpy()[is_hold], p_mae):.3f}")

    cm = CostModel(costs, spec); bt = Backtester(bars, cm, contract_size=spec.contract_size)
    hold = ds[is_hold].reset_index(drop=True)

    def run(tp_arr, sl_arr):
        sig = []
        for k, r in enumerate(hold.itertuples()):
            ei, side, vol = int(r.entry_idx), int(r.side), a[int(r.entry_idx)]
            entry = close[ei]
            sig.append({"entry_idx": ei, "side": side, "tp_level": entry + tp_arr[k] * vol * side,
                        "sl_level": entry - sl_arr[k] * vol * side, "max_hold_bars": H, "lots": 1.0})
        return bt.run(pd.DataFrame(sig)).stats

    nh = len(hold)
    fixed = run(np.full(nh, 2.0), np.full(nh, 1.0))
    learned = run(np.clip(p_mfe, 0.5, 10.0), np.clip(p_mae * 1.25, 0.5, 6.0))

    def line(name, st):
        print(f"  {name:16s} n={st.get('n_trades',0):4d} win={st.get('win_rate',float('nan')):.3f} "
              f"net/trade={st.get('net_mean',0):7.2f} total={st.get('net_total',0):8.1f}")
    print("\nHOLDOUT backtest (unseen data), same entries:")
    line("fixed ATR 2:1", fixed); line("AI-sized SL/TP", learned)
    fn, ln = fixed.get("net_mean") or 0, learned.get("net_mean") or 0
    print(f"\nVERDICT: AI levels {'SURVIVE OOS (net>fixed AND >0)' if (ln > fn and ln > 0) else 'do NOT beat fixed OOS'}")

    # --- walk-forward consistency: is the single-holdout result a fluke? ----- #
    print("\nWALK-FORWARD (expanding train -> next block), AI net vs fixed net per fold:")
    order = np.argsort(ds["entry_idx"].to_numpy())
    dso = ds.iloc[order].reset_index(drop=True); Xo = X.iloc[order].reset_index(drop=True)
    K = 6
    blocks = np.array_split(np.arange(len(dso)), K)
    fold_ai, fold_fixed = [], []
    for k in range(2, K):
        tr = np.concatenate(blocks[:k]); te = blocks[k]
        if len(tr) < 200 or len(te) < 40:
            continue
        mf2 = clone(_regressor()).fit(Xo.iloc[tr], dso["mfe_R"].to_numpy()[tr])
        ma2 = clone(_regressor()).fit(Xo.iloc[tr], dso["mae_R"].to_numpy()[tr])
        sub = dso.iloc[te].reset_index(drop=True)
        pf, pa = mf2.predict(Xo.iloc[te]), ma2.predict(Xo.iloc[te])

        def run2(tp_arr, sl_arr, sub=sub):
            sig = []
            for kk, r in enumerate(sub.itertuples()):
                ei, side, vol = int(r.entry_idx), int(r.side), a[int(r.entry_idx)]
                entry = close[ei]
                sig.append({"entry_idx": ei, "side": side, "tp_level": entry + tp_arr[kk] * vol * side,
                            "sl_level": entry - sl_arr[kk] * vol * side, "max_hold_bars": H, "lots": 1.0})
            return bt.run(pd.DataFrame(sig)).stats
        fx = run2(np.full(len(te), 2.0), np.full(len(te), 1.0))
        lr = run2(np.clip(pf, 0.5, 10.0), np.clip(pa * 1.25, 0.5, 6.0))
        fxn, lrn = fx.get("net_mean") or 0, lr.get("net_mean") or 0
        fold_ai.append(lrn); fold_fixed.append(fxn)
        better = lrn > fxn and lrn > 0
        print(f"  fold {k}: n={len(te):4d}  fixed={fxn:7.1f}  AI={lrn:7.1f}  {'AI better+pos' if better else 'no'}")

    # Single source of truth for the deploy gate (>=2/3 folds AND holdout) — backend.models.levels.
    verdict = levels_wf_verdict(fold_ai, fold_fixed, ln, fn)
    print(f"\nWALK-FORWARD VERDICT: AI beat fixed AND net>0 in {verdict.wins}/{verdict.folds} folds "
          f"-> {'ROBUST — eligible to deploy' if verdict.robust else 'NOT robust — keep fixed-ATR'} "
          f"({verdict.reason()})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
