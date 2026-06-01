"""Expert strategy search: {entry rule x target profile x timeframe} -> honest win
rate AND net expectancy (cost-aware). Answers the trader's question directly: which
ENTRY LOCATION + TP/SL profile gives a high win rate, and does it stay profitable
after spread + slippage? No model gating here — this is the raw setup quality.

Win rate is the share of resolved trades that hit TP before SL (triple-barrier).
net/trade is from the real Backtester (recorded spread + slippage). Both shown so the
win-rate <-> R:R tradeoff is explicit: a closer TP raises win rate but shrinks reward.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from backend.backtest.costs import CostModel  # noqa: E402
from backend.backtest.engine import Backtester  # noqa: E402
from backend.data.parquet_store import ParquetStore  # noqa: E402
from backend.features.build import build_features  # noqa: E402
from backend.labeling.primary import primary_events  # noqa: E402
from backend.labeling.triple_barrier import BarrierConfig, triple_barrier_labels  # noqa: E402
from backend.utils.config import effective_costs, load_config  # noqa: E402
from backend.utils.indicators import atr  # noqa: E402

# (tp_atr_mult, sl_atr_mult, label) — breakeven win rate = sl/(tp+sl) before costs.
PROFILES = [
    (1.5, 0.5, "3.0:1"),   # be 25%
    (1.0, 0.5, "2.0:1"),   # be 33%
    (1.5, 1.0, "1.5:1"),   # be 40%
    (1.0, 1.0, "1.0:1"),   # be 50%
    (1.0, 1.5, "1:1.5"),   # be 60%
    (0.6, 1.2, "1:2.0"),   # be 67%
    (0.5, 1.5, "1:3.0"),   # be 75%
]
PRIMARIES = ["pullback", "breakout", "sweep", "trend"]
TIMEFRAMES = ["4h", "1h"]


def main() -> int:
    cfg, syms = load_config()
    spec = syms.get()
    costs = effective_costs(cfg, spec)
    al = cfg.labeling.vol.lookback
    store = ParquetStore(cfg.storage.root)

    rows = []
    for tf in TIMEFRAMES:
        bars = store.read(spec.name, tf).reset_index(drop=True)
        feats = build_features(bars, atr_lookback=al, timeframe=tf)
        a = atr(bars, al)
        av = a.to_numpy(float)
        cm = CostModel(costs, spec)
        bt = Backtester(bars, cm, contract_size=spec.contract_size)
        for prim in PRIMARIES:
            ev = primary_events(bars, feats, prim)
            if ev.empty:
                continue
            idxs = ev["entry_idx"].to_numpy(int)
            sides = ev["side"].to_numpy(int)
            for tp, sl, lbl in PROFILES:
                bcfg = BarrierConfig(tp, sl, cfg.labeling.barriers.max_hold_bars,
                                     intrabar=cfg.backtest.intrabar_fill)
                tb = triple_barrier_labels(bars, idxs, sides, bcfg, atr_lookback=al, atr_series=a)
                res = tb[~tb["right_censored"].astype(bool)] if "right_censored" in tb else tb
                n = len(res)
                if n < 30:
                    continue
                wins = int((res["outcome"] == "tp").sum())
                wr = wins / n
                # cost-aware net via backtester
                sig = []
                for ei, side in zip(idxs, sides, strict=True):
                    vol = av[ei]
                    if not np.isfinite(vol) or vol <= 0:
                        continue
                    entry = bars["close"].iloc[ei]
                    sig.append({"entry_idx": int(ei), "side": int(side),
                                "tp_level": entry + tp * vol * side, "sl_level": entry - sl * vol * side,
                                "max_hold_bars": bcfg.max_hold_bars, "lots": 1.0})
                stats = bt.run(pd.DataFrame(sig)).stats
                rows.append({"tf": tf, "primary": prim, "profile": lbl, "n": n,
                             "win_rate": round(wr, 3), "net_mean": round(stats.get("net_mean") or 0, 1)})

    rows.sort(key=lambda r: r["win_rate"], reverse=True)
    print(f"\n{'tf':4s} {'primary':9s} {'profile':7s} {'n':>5s} {'win_rate':>8s} {'net/trade':>10s}")
    for r in rows:
        flag = "  <= >=75% win" if r["win_rate"] >= 0.75 else ""
        prof = "  +EV" if r["net_mean"] > 0 else ""
        print(f"{r['tf']:4s} {r['primary']:9s} {r['profile']:7s} {r['n']:5d} "
              f"{r['win_rate']:8.3f} {r['net_mean']:10.1f}{prof}{flag}")

    hi = [r for r in rows if r["win_rate"] >= 0.75]
    profit_hi = [r for r in hi if r["net_mean"] > 0]
    print(f"\n>=75% win configs: {len(hi)}  | of those net-positive: {len(profit_hi)}")
    for r in profit_hi:
        print(f"   -> {r['tf']}/{r['primary']}/{r['profile']}  win={r['win_rate']}  net/trade={r['net_mean']}")
    if hi and not profit_hi:
        print("   -> every >=75%-win profile is net-NEGATIVE (tight TP can't pay the costs+R:R). ")
    # best by expectancy
    best = max(rows, key=lambda r: r["net_mean"]) if rows else None
    if best:
        print(f"\nbest net/trade: {best['tf']}/{best['primary']}/{best['profile']} "
              f"win={best['win_rate']} net={best['net_mean']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
