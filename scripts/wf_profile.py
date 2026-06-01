"""Temporal robustness of the fixed-rule candidates (no model): split the timeline
into chronological segments and report win rate + net/trade per segment. A real edge
holds across MOST segments; an in-sample mirage concentrates in one.

Candidates: 4h/breakout/1:3 (the >=75%-win config) vs 4h/breakout/1.5:1 (best net).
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

CANDIDATES = [(0.5, 1.5, "1:3 (>=75% win)"), (1.5, 1.0, "1.5:1 (best net)")]
SEGMENTS = 5


def main() -> int:
    cfg, syms = load_config()
    spec = syms.get()
    costs = effective_costs(cfg, spec)
    al = cfg.labeling.vol.lookback
    bars = ParquetStore(cfg.storage.root).read(spec.name, "4h").reset_index(drop=True)
    feats = build_features(bars, atr_lookback=al, timeframe="4h")
    a = atr(bars, al)
    av = a.to_numpy(float)
    cm = CostModel(costs, spec)
    bt = Backtester(bars, cm, contract_size=spec.contract_size)
    ev = primary_events(bars, feats, "breakout")
    idxs = ev["entry_idx"].to_numpy(int)
    sides = ev["side"].to_numpy(int)

    # chronological segment boundaries over bar index
    seg_edges = np.linspace(0, len(bars), SEGMENTS + 1).astype(int)

    for tp, sl, lbl in CANDIDATES:
        bcfg = BarrierConfig(tp, sl, cfg.labeling.barriers.max_hold_bars, intrabar=cfg.backtest.intrabar_fill)
        tb = triple_barrier_labels(bars, idxs, sides, bcfg, atr_lookback=al, atr_series=a)
        tb = tb.set_index("entry_idx")
        print(f"\n=== 4h / breakout / {lbl} ===")
        print(f"{'segment':18s} {'n':>4s} {'win_rate':>8s} {'net/trade':>10s}")
        seg_wr, seg_net = [], []
        for s in range(SEGMENTS):
            lo, hi = seg_edges[s], seg_edges[s + 1]
            mask = (idxs >= lo) & (idxs < hi)
            si, ss = idxs[mask], sides[mask]
            res = tb.loc[[i for i in si if i in tb.index]]
            res = res[~res["right_censored"].astype(bool)] if "right_censored" in res else res
            n = len(res)
            if n < 15:
                print(f"  seg{s+1} (<15 trades)")
                continue
            wr = (res["outcome"] == "tp").mean()
            sig = []
            for ei, side in zip(si, ss, strict=True):
                vol = av[ei]
                if not np.isfinite(vol) or vol <= 0:
                    continue
                entry = bars["close"].iloc[ei]
                sig.append({"entry_idx": int(ei), "side": int(side),
                            "tp_level": entry + tp * vol * side, "sl_level": entry - sl * vol * side,
                            "max_hold_bars": bcfg.max_hold_bars, "lots": 1.0})
            net = bt.run(pd.DataFrame(sig)).stats.get("net_mean") or 0.0
            t0 = str(bars["time_utc"].iloc[lo])[:10]
            print(f"  {t0}      {n:4d} {wr:8.3f} {net:10.1f}")
            seg_wr.append(wr)
            seg_net.append(net)
        if seg_wr:
            pos = sum(1 for x in seg_net if x > 0)
            print(f"  -> segments win>=75%: {sum(1 for x in seg_wr if x>=0.75)}/{len(seg_wr)} | "
                  f"net-positive: {pos}/{len(seg_net)} | mean win {np.mean(seg_wr):.3f} | mean net {np.mean(seg_net):.1f}")
    print("\nA robust edge is net-positive in MOST segments, not one. Read accordingly.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
