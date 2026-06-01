"""AI that helps place SL/TP: learn the near-term excursion, then size stops/targets.

Direction is unpredictable from OHLCV (proven, AUC~0.5) — but VOLATILITY is autocorrelated
and far more learnable. So instead of asking the AI 'which way', we ask it 'how far':
two LightGBM regressors predict, per entry, the favourable (MFE) and adverse (MAE)
excursion over the next H bars in ATR units. SL/TP are then sized from the PREDICTED
adverse/favourable move instead of a fixed ATR multiple.

Honest test (purged, OOS): (1) can the AI predict excursion at all (OOS R^2 > 0)? and
(2) do the learned SL/TP beat fixed-ATR levels net of costs, on the confluence_ha trades?

    .\\.venv\\Scripts\\python.exe scripts\\train_levels.py --timeframe 15m --primary confluence_ha
"""

from __future__ import annotations

import argparse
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
from backend.features.build import build_features  # noqa: E402
from backend.features.registry import feature_columns  # noqa: E402
from backend.labeling.primary import primary_events  # noqa: E402
from backend.utils.config import effective_costs, load_config  # noqa: E402
from backend.utils.indicators import atr  # noqa: E402
from backend.validation.purged_cv import purged_kfold_splits  # noqa: E402


def _regressor():
    try:
        from lightgbm import LGBMRegressor
        return LGBMRegressor(n_estimators=300, learning_rate=0.03, num_leaves=15, max_depth=4,
                             min_child_samples=50, subsample=0.8, colsample_bytree=0.8,
                             n_jobs=-1, verbose=-1)
    except Exception:
        from sklearn.ensemble import HistGradientBoostingRegressor
        return HistGradientBoostingRegressor(max_depth=4, learning_rate=0.05)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--timeframe", default="15m")
    ap.add_argument("--primary", default="confluence_ha")
    ap.add_argument("--horizon", type=int, default=24)
    args = ap.parse_args()
    H = args.horizon

    cfg, syms = load_config()
    spec = syms.get()
    costs = effective_costs(cfg, spec)
    al = cfg.labeling.vol.lookback
    bars = ParquetStore(cfg.storage.root).read(spec.name, args.timeframe).reset_index(drop=True)
    feats = build_features(bars, atr_lookback=al, timeframe=args.timeframe)
    a = atr(bars, al).to_numpy(float)
    high = bars["high"].to_numpy(float); low = bars["low"].to_numpy(float); close = bars["close"].to_numpy(float)
    n = len(bars)

    ev = primary_events(bars, feats, args.primary)
    ev = ev[(ev["entry_idx"] >= 1) & (ev["entry_idx"] < n - H)]
    cols = feature_columns()

    rows = []
    for r in ev.itertuples():
        ei, side = int(r.entry_idx), int(r.side)
        vol = a[ei]
        if not (np.isfinite(vol) and vol > 0):
            continue
        seg = slice(ei + 1, ei + H + 1)
        entry = close[ei]
        if side > 0:
            mfe = (high[seg].max() - entry) / vol
            mae = (entry - low[seg].min()) / vol
        else:
            mfe = (entry - low[seg].min()) / vol
            mae = (high[seg].max() - entry) / vol
        rows.append((ei, side, max(mfe, 0.0), max(mae, 0.0)))
    ds = pd.DataFrame(rows, columns=["entry_idx", "side", "mfe_R", "mae_R"])
    X = feats.iloc[ds["entry_idx"].to_numpy(int)][cols].reset_index(drop=True)
    keep = X.dropna().index
    ds, X = ds.iloc[keep].reset_index(drop=True), X.iloc[keep].reset_index(drop=True)
    t_entry = ds["entry_idx"].to_numpy(); t_touch = (ds["entry_idx"] + H).to_numpy()
    print(f"{args.primary}/{args.timeframe}: {len(ds)} events | predicting MFE/MAE over {H} bars")

    # --- purged-CV OOS predictions of MFE & MAE ----------------------------- #
    oos = np.full(len(ds), np.nan)
    oos_mae = np.full(len(ds), np.nan)
    for tr, te in purged_kfold_splits(t_entry, t_touch, n_splits=5, embargo_frac=0.01):
        if len(tr) < 100:
            continue
        mf = clone(_regressor()).fit(X.iloc[tr], ds["mfe_R"].to_numpy()[tr])
        ma = clone(_regressor()).fit(X.iloc[tr], ds["mae_R"].to_numpy()[tr])
        oos[te] = mf.predict(X.iloc[te])
        oos_mae[te] = ma.predict(X.iloc[te])
    m = np.isfinite(oos) & np.isfinite(oos_mae)
    r2_mfe = r2_score(ds["mfe_R"].to_numpy()[m], oos[m])
    r2_mae = r2_score(ds["mae_R"].to_numpy()[m], oos_mae[m])
    print(f"OOS R^2  MFE={r2_mfe:.3f}   MAE={r2_mae:.3f}   (>0 means excursion is predictable)")

    # --- backtest: fixed ATR vs learned levels ------------------------------ #
    cm = CostModel(costs, spec); bt = Backtester(bars, cm, contract_size=spec.contract_size)

    def run(tp_mult_arr, sl_mult_arr):
        sig = []
        sub = ds.iloc[np.where(m)[0]]
        tpv, slv = tp_mult_arr[m], sl_mult_arr[m]
        for k, r in enumerate(sub.itertuples()):
            ei, side, vol = int(r.entry_idx), int(r.side), a[int(r.entry_idx)]
            entry = close[ei]
            sl = entry - slv[k] * vol * side
            tp = entry + tpv[k] * vol * side
            sig.append({"entry_idx": ei, "side": side, "tp_level": tp, "sl_level": sl,
                        "max_hold_bars": H, "lots": 1.0})
        res = bt.run(pd.DataFrame(sig))
        return res.stats

    nm = m.sum()
    fixed = run(np.full(len(ds), 2.0), np.full(len(ds), 1.0))  # fixed ATR 2:1
    # learned: SL just beyond predicted adverse (+25% margin), TP at predicted favourable
    sl_learned = np.clip(oos_mae * 1.25, 0.5, 6.0)
    tp_learned = np.clip(oos, 0.5, 10.0)
    learned = run(tp_learned, sl_learned)

    def line(name, st):
        print(f"  {name:16s} n={st.get('n_trades',0):5d}  win={st.get('win_rate',float('nan')):.3f}  "
              f"net/trade={st.get('net_mean',0):7.2f}  net_total={st.get('net_total',0):9.1f}")
    print("\nBacktest (gross of nothing — costs included), same entries, different SL/TP:")
    line("fixed ATR 2:1", fixed)
    line("AI-sized SL/TP", learned)
    print("\nVERDICT:", "AI levels improve net" if (learned.get('net_mean') or -9) > (fixed.get('net_mean') or 0)
          else "AI levels do NOT beat fixed ATR")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
