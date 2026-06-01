"""Honest edge search for Tha'al HA-ATR strategy vs baselines.

Compares thaal_ha_atr primary rule against breakout, pullback, trend primaries
on 4h and 1h timeframes. Reports win rate AND net expectancy (cost-aware) for
multiple R:R profiles. Also runs temporal robustness (segments) to verify the
result is not from a single time period.

Per doctrine: win rate alone is meaningless — the verdict is based on net/trade
after spread+slippage, compared to baselines, across most temporal segments.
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

PROFILES = [
    (1.5, 0.5, "3.0:1"),   # breakeven 25%
    (1.5, 1.0, "1.5:1"),   # breakeven 40%
    (1.0, 1.0, "1.0:1"),   # breakeven 50%
    (0.5, 1.5, "1:3.0"),   # breakeven 75%
]

PRIMARIES = ["thaal_ha_atr", "breakout", "pullback", "trend"]
TIMEFRAMES = ["4h", "1h"]
SEGMENTS = 5


def backtest_signals(
    bt: Backtester,
    bars: pd.DataFrame,
    idxs: np.ndarray,
    sides: np.ndarray,
    av: np.ndarray,
    tp: float,
    sl: float,
    max_hold: int,
) -> dict:
    """Run backtest on given signals, return stats."""
    sig = []
    for ei, side in zip(idxs, sides, strict=True):
        vol = av[ei]
        if not np.isfinite(vol) or vol <= 0:
            continue
        entry = bars["close"].iloc[ei]
        sig.append({
            "entry_idx": int(ei),
            "side": int(side),
            "tp_level": entry + tp * vol * side,
            "sl_level": entry - sl * vol * side,
            "max_hold_bars": max_hold,
            "lots": 1.0,
        })
    if not sig:
        return {"n_trades": 0, "win_rate": float("nan"), "net_mean": 0.0}
    return bt.run(pd.DataFrame(sig)).stats


def main() -> int:
    cfg, syms = load_config()
    spec = syms.get()
    costs = effective_costs(cfg, spec)
    al = cfg.labeling.vol.lookback
    max_hold = cfg.labeling.barriers.max_hold_bars
    store = ParquetStore(cfg.storage.root)

    print("=" * 80)
    print("THAAL HA-ATR STRATEGY SEARCH")
    print("Comparing thaal_ha_atr vs baselines (breakout, pullback, trend)")
    print("=" * 80)

    all_rows = []

    for tf in TIMEFRAMES:
        print(f"\n{'='*40}")
        print(f"TIMEFRAME: {tf}")
        print(f"{'='*40}")

        bars = store.read(spec.name, tf).reset_index(drop=True)
        feats = build_features(bars, atr_lookback=al, timeframe=tf)
        a = atr(bars, al)
        av = a.to_numpy(float)
        cm = CostModel(costs, spec)
        bt = Backtester(bars, cm, contract_size=spec.contract_size)

        for prim in PRIMARIES:
            try:
                ev = primary_events(bars, feats, prim, cooldown=3)
            except Exception as e:
                print(f"  {prim}: ERROR - {e}")
                continue

            if ev.empty:
                print(f"  {prim}: no signals")
                continue

            idxs = ev["entry_idx"].to_numpy(int)
            sides = ev["side"].to_numpy(int)

            print(f"\n  PRIMARY: {prim} (n={len(ev)} signals)")
            print(f"  {'profile':8s} {'n_trades':>8s} {'win_rate':>8s} {'net/trade':>10s} {'breakeven':>10s}")

            for tp, sl, lbl in PROFILES:
                bcfg = BarrierConfig(tp, sl, max_hold, intrabar=cfg.backtest.intrabar_fill)
                tb = triple_barrier_labels(bars, idxs, sides, bcfg, atr_lookback=al, atr_series=a)
                res = tb[~tb["right_censored"].astype(bool)] if "right_censored" in tb else tb
                n = len(res)
                if n < 20:
                    continue

                wr = (res["outcome"] == "tp").mean()
                be = sl / (tp + sl)  # breakeven win rate

                stats = backtest_signals(bt, bars, idxs, sides, av, tp, sl, max_hold)
                net = stats.get("net_mean", 0.0) or 0.0

                flag = "  +EV" if net > 0 else ""
                print(f"  {lbl:8s} {n:8d} {wr:8.3f} {net:10.1f} {be:10.1%}{flag}")

                all_rows.append({
                    "tf": tf,
                    "primary": prim,
                    "profile": lbl,
                    "n": n,
                    "win_rate": round(wr, 4),
                    "net_mean": round(net, 1),
                    "breakeven": round(be, 4),
                })

    # Summary table
    print("\n" + "=" * 80)
    print("SUMMARY: All configurations sorted by net/trade")
    print("=" * 80)
    all_rows.sort(key=lambda r: r["net_mean"], reverse=True)
    print(f"{'tf':4s} {'primary':14s} {'profile':8s} {'n':>5s} {'win':>6s} {'net/t':>8s} {'be':>6s}")
    for r in all_rows[:20]:
        flag = " +EV" if r["net_mean"] > 0 else ""
        print(f"{r['tf']:4s} {r['primary']:14s} {r['profile']:8s} {r['n']:5d} "
              f"{r['win_rate']:6.3f} {r['net_mean']:8.1f} {r['breakeven']:6.1%}{flag}")

    # Temporal robustness for best thaal config
    thaal_rows = [r for r in all_rows if r["primary"] == "thaal_ha_atr" and r["net_mean"] > 0]
    if thaal_rows:
        best = thaal_rows[0]
        print("\n" + "=" * 80)
        print(f"TEMPORAL ROBUSTNESS: {best['tf']}/{best['primary']}/{best['profile']}")
        print("=" * 80)
        run_temporal_robustness(store, cfg, spec, costs, best["tf"], best["profile"])

    # Final verdict
    print("\n" + "=" * 80)
    print("VERDICT")
    print("=" * 80)
    thaal_pos = [r for r in all_rows if r["primary"] == "thaal_ha_atr" and r["net_mean"] > 0]
    baseline_pos = [r for r in all_rows if r["primary"] != "thaal_ha_atr" and r["net_mean"] > 0]

    if not thaal_pos:
        print("thaal_ha_atr: NO net-positive configurations found.")
        print("VERDICT: NO EDGE for thaal_ha_atr")
    else:
        best_thaal = max(thaal_pos, key=lambda r: r["net_mean"])
        best_baseline = max(baseline_pos, key=lambda r: r["net_mean"]) if baseline_pos else None
        print(f"Best thaal_ha_atr: {best_thaal['tf']}/{best_thaal['profile']} "
              f"net={best_thaal['net_mean']:.1f}")
        if best_baseline:
            print(f"Best baseline:     {best_baseline['tf']}/{best_baseline['primary']}/{best_baseline['profile']} "
                  f"net={best_baseline['net_mean']:.1f}")
            if best_thaal["net_mean"] > best_baseline["net_mean"]:
                print("VERDICT: thaal_ha_atr BEATS baselines (needs temporal robustness confirmation)")
            else:
                print("VERDICT: thaal_ha_atr does NOT beat best baseline")
        else:
            print("VERDICT: thaal_ha_atr is the only net-positive configuration")

    return 0


def run_temporal_robustness(store, cfg, spec, costs, tf: str, profile: str) -> None:
    """Check if the configuration holds across temporal segments."""
    tp_sl_map = {
        "3.0:1": (1.5, 0.5),
        "1.5:1": (1.5, 1.0),
        "1.0:1": (1.0, 1.0),
        "1:3.0": (0.5, 1.5),
    }
    tp, sl = tp_sl_map.get(profile, (1.5, 1.0))

    bars = store.read(spec.name, tf).reset_index(drop=True)
    feats = build_features(bars, atr_lookback=cfg.labeling.vol.lookback, timeframe=tf)
    a = atr(bars, cfg.labeling.vol.lookback)
    av = a.to_numpy(float)
    cm = CostModel(costs, spec)
    bt = Backtester(bars, cm, contract_size=spec.contract_size)

    ev = primary_events(bars, feats, "thaal_ha_atr", cooldown=3)
    if ev.empty:
        print("  No signals")
        return

    idxs = ev["entry_idx"].to_numpy(int)
    sides = ev["side"].to_numpy(int)

    seg_edges = np.linspace(0, len(bars), SEGMENTS + 1).astype(int)
    seg_results = []

    print(f"  {'segment':18s} {'n':>4s} {'win_rate':>8s} {'net/trade':>10s}")
    for s in range(SEGMENTS):
        lo, hi = seg_edges[s], seg_edges[s + 1]
        mask = (idxs >= lo) & (idxs < hi)
        si, ss = idxs[mask], sides[mask]

        if len(si) < 10:
            print(f"  seg{s+1} (<10 trades)")
            continue

        stats = backtest_signals(bt, bars, si, ss, av, tp, sl, cfg.labeling.barriers.max_hold_bars)
        net = stats.get("net_mean", 0.0) or 0.0
        wr = stats.get("win_rate", float("nan"))

        t0 = str(bars["time_utc"].iloc[lo])[:10]
        print(f"  {t0}      {len(si):4d} {wr:8.3f} {net:10.1f}")
        seg_results.append(net)

    if seg_results:
        pos = sum(1 for x in seg_results if x > 0)
        print(f"\n  Segments net-positive: {pos}/{len(seg_results)}")
        if pos >= len(seg_results) * 0.6:
            print("  -> TEMPORALLY ROBUST (majority of segments positive)")
        else:
            print("  -> NOT ROBUST (minority of segments positive)")


if __name__ == "__main__":
    raise SystemExit(main())
