"""Per-losing-trade common-factor analysis (causal, descriptive).

For every trade the live strategy would take, record the OUTCOME plus the causal feature
context at the entry bar, then compute win-rate / net per factor bin to surface where losses
CONCENTRATE — and split first-half vs second-half in time to flag whether a "bad cell" is
time-STABLE or a fluke. Output is a JSON the analyst (and you) reason over.

IMPORTANT: a low-win-rate cell here is a HYPOTHESIS to test through the gate, never a
conclusion — slicing losers in-sample and "avoiding" them is exactly what overfitting looks
like. The time-stability split is a cheap first guard; the real test is walk-forward+lockbox.

    .\\.venv\\Scripts\\python.exe scripts\\loss_factors.py --tf 5m --primary confluence_ha --config-dir config_hist --root storage/research_hist
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from backend.backtest.costs import CostModel  # noqa: E402
from backend.data.parquet_store import ParquetStore  # noqa: E402
from backend.research.diagnostics import _events_with_levels  # noqa: E402
from backend.research.lockbox import Lockbox  # noqa: E402
from backend.research.spaces import ResearchSpec  # noqa: E402
from backend.utils.config import effective_costs, load_config  # noqa: E402
from backend.utils.indicators import atr  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tf", default="5m")
    ap.add_argument("--primary", default="confluence_ha")
    ap.add_argument("--features", default="lean+ctx+vwap")
    ap.add_argument("--barrier", default="structure", choices=["atr", "structure", "event"])
    ap.add_argument("--rr", type=float, default=2.0)
    ap.add_argument("--max-hold", type=int, default=24)
    ap.add_argument("--root", default="storage/research_lowtf")
    ap.add_argument("--config-dir", default="config")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    cfg, syms = load_config(args.config_dir)
    s = syms.get(); costs = effective_costs(cfg, s); al = cfg.labeling.vol.lookback
    store = ParquetStore(cfg.storage.root)
    lb = Lockbox.load_or_create(store, s.name, timeframes=cfg.timeframes, root=args.root)
    bars = lb.research_bars(args.tf).reset_index(drop=True)

    spec = ResearchSpec(timeframe=args.tf, primary=args.primary, feature_set_name=args.features,
                        tp=2.0, sl=1.0, max_hold=args.max_hold, threshold_quantile=0.85,
                        barrier_mode=args.barrier, rr=args.rr)
    ev, feats, a = _events_with_levels(bars, spec, al)
    if ev.empty:
        print("no events"); return 1

    high = bars["high"].to_numpy(float); low = bars["low"].to_numpy(float)
    close = bars["close"].to_numpy(float); spread = bars["spread_points"].to_numpy(float)
    n = len(bars); H = args.max_hold
    cm = CostModel(costs, s)
    t = pd.to_datetime(bars["time_utc"], utc=True)
    hour = t.dt.hour.to_numpy(int); dow = t.dt.dayofweek.to_numpy(int)

    def col(name):
        return feats[name].to_numpy(float) if name in feats.columns else np.full(n, np.nan)
    regime = col("regime_code"); htf = col("htf_trend_dir"); atrz = col("regime_atr_z")
    rsi = col("mom_rsi"); vwap = col("vwap_dist_atr"); bos = col("struct_bos_dir")
    sess_cols = [c for c in ("session_london", "session_overlap", "session_newyork", "session_asia") if c in feats]

    rows = []
    for r in ev.itertuples():
        ei, side, tp, sl = int(r.entry_idx), int(r.side), float(r.tp_level), float(r.sl_level)
        if ei >= n - 1 or not (np.isfinite(tp) and np.isfinite(sl)):
            continue
        R = abs(close[ei] - sl)
        if R <= 0:
            continue
        scan_end = min(ei + H, n - 1)
        exit_idx, outcome, exit_price = scan_end, "timeout", close[scan_end]
        for i in range(ei + 1, scan_end + 1):
            tp_hit = high[i] >= tp if side > 0 else low[i] <= tp
            sl_hit = low[i] <= sl if side > 0 else high[i] >= sl
            if sl_hit:
                exit_idx, outcome, exit_price = i, "sl", sl; break
            if tp_hit:
                exit_idx, outcome, exit_price = i, "tp", tp; break
        gross = (exit_price - close[ei]) * side * s.contract_size
        cost = cm.per_fill_cash(1.0, spread[ei]) + cm.per_fill_cash(1.0, spread[exit_idx])
        net = gross - cost
        sess = next((c.replace("session_", "") for c in sess_cols if feats[c].to_numpy(float)[ei] > 0), "none")
        rows.append({
            "year": int(t.iloc[ei].year), "win": net > 0, "net": net, "outcome": outcome,
            "regime": {0: "range", 1: "trend", 2: "highvol"}.get(int(regime[ei]) if np.isfinite(regime[ei]) else -1, "na"),
            "session": sess,
            "htf_align": "aligned" if (np.isfinite(htf[ei]) and np.sign(htf[ei]) == side) else "against",
            "entry_type": "bos" if (np.isfinite(bos[ei]) and bos[ei] == side) else "trend",
            "atr_z": pd.cut([atrz[ei]], [-9, 0, 1, 2, 99], labels=["<0", "0-1", "1-2", ">2"])[0] if np.isfinite(atrz[ei]) else "na",
            "rsi": pd.cut([rsi[ei]], [0, 30, 50, 70, 100], labels=["<30", "30-50", "50-70", ">70"])[0] if np.isfinite(rsi[ei]) else "na",
            "vwap_align": "aligned" if (np.isfinite(vwap[ei]) and np.sign(vwap[ei]) == side) else "against",
            "hour": hour[ei], "dow": dow[ei],
        })
    df = pd.DataFrame(rows)
    if df.empty:
        print("no resolvable trades"); return 1

    base_wr = float(df["win"].mean()); base_net = float(df["net"].mean())
    half = df["year"].median()
    out = {"strategy": spec.label(), "n_trades": len(df),
           "base_win_rate": round(base_wr, 3), "base_net": round(base_net, 1),
           "factors": {}}

    def analyze_factor(cols):
        g = df.groupby(cols, observed=True)
        res = []
        for key, sub in g:
            if len(sub) < 200:  # ignore tiny cells (noise)
                continue
            early = sub[sub["year"] <= half]; late = sub[sub["year"] > half]
            res.append({
                "cell": key if isinstance(key, str) else "/".join(map(str, key)),
                "n": int(len(sub)), "win_rate": round(float(sub["win"].mean()), 3),
                "net": round(float(sub["net"].mean()), 1),
                # time stability: net in first half vs second half (both negative+similar = stable)
                "net_early": round(float(early["net"].mean()), 1) if len(early) >= 100 else None,
                "net_late": round(float(late["net"].mean()), 1) if len(late) >= 100 else None,
            })
        return sorted(res, key=lambda d: d["net"])  # worst first

    for name, cols in [("regime", ["regime"]), ("session", ["session"]),
                       ("htf_align", ["htf_align"]), ("entry_type", ["entry_type"]),
                       ("atr_z", ["atr_z"]), ("rsi", ["rsi"]), ("vwap_align", ["vwap_align"]),
                       ("dow", ["dow"]),
                       ("regime+session", ["regime", "session"]),
                       ("htf_align+regime", ["htf_align", "regime"]),
                       ("entry_type+regime", ["entry_type", "regime"])]:
        out["factors"][name] = analyze_factor(cols)

    out_path = Path(args.out) if args.out else Path("storage") / f"loss_factors_{args.tf}_{args.primary}.json"
    out_path.write_text(json.dumps(out, ensure_ascii=False, indent=2, default=float), encoding="utf-8")
    print(f"wrote {out_path}  (n_trades={len(df)}, base_wr={base_wr:.3f}, base_net={base_net:.1f})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
