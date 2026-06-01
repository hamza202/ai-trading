"""Milestone report: prove the backtester on REAL XAUUSD history + run dumb baselines.

Follows the backtest-protocol skill (Step 0 engine validation, Step 3 realistic
costs, Step 4 baselines). Steps 1/2/5 (purged CV, walk-forward, DSR/PBO) apply
only once a MODEL exists and are deferred to a later milestone.

    .\\.venv\\Scripts\\python.exe scripts\\run_proof.py --timeframe 1h
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from backend.backtest.costs import CostModel  # noqa: E402
from backend.backtest.engine import Backtester  # noqa: E402
from backend.backtest.proof import run_proof  # noqa: E402
from backend.baselines.always_long import buy_and_hold_signals  # noqa: E402
from backend.baselines.atr_breakout import atr_breakout_signals  # noqa: E402
from backend.baselines.random_entry import random_entry_signals  # noqa: E402
from backend.data.parquet_store import ParquetStore  # noqa: E402
from backend.utils.config import effective_costs, load_config  # noqa: E402
from backend.utils.indicators import atr  # noqa: E402


def _fmt_stats(name: str, stats: dict) -> str:
    if stats.get("n_trades", 0) == 0:
        return f"  {name:18s}  (no trades)"
    return (
        f"  {name:18s}  n={stats['n_trades']:<6d} win={stats['win_rate']*100:5.1f}%  "
        f"gross={stats['gross_total']:12,.0f}  cost={stats['cost_total']:11,.0f}  "
        f"net={stats['net_total']:12,.0f}  net/trade={stats['net_mean']:8.2f}"
    )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--timeframe", default="1h")
    ap.add_argument("--symbol", default=None)
    ap.add_argument("--n-trades", type=int, default=4000)
    ap.add_argument("--n-seeds", type=int, default=8)
    ap.add_argument("--config", default="config")
    args = ap.parse_args()

    cfg, syms = load_config(args.config)
    spec = syms.get(args.symbol)
    store = ParquetStore(cfg.storage.root)
    bars = store.read(spec.name, args.timeframe)
    costs = effective_costs(cfg, spec)
    a = atr(bars, cfg.labeling.vol.lookback)
    cm = CostModel(costs, spec)
    bt = Backtester(bars, cm, intrabar=cfg.backtest.intrabar_fill, contract_size=spec.contract_size,
                    initial_equity=cfg.backtest.initial_equity)

    t0, t1 = bars["time_utc"].iloc[0], bars["time_utc"].iloc[-1]
    print("=" * 78)
    print(f"  BACKTESTER PROOF + BASELINES  |  {spec.name}  {args.timeframe}")
    print(f"  bars={len(bars):,}  range {t0.date()} -> {t1.date()}  ({(t1-t0).days} days)")
    print("=" * 78)

    print("\n-- Cost assumptions (backtest-protocol Step 3) --")
    print(f"  spread: REAL per-bar recorded (median {bars['spread_points'].median():.0f} pts, "
          f"95% {bars['spread_points'].quantile(0.95):.0f}, max {bars['spread_points'].max():.0f})")
    print(f"  commission/lot={costs.commission_per_lot}  slippage_points={costs.slippage_points}  "
          f"news_mult={costs.news_spread_mult}  charged on BOTH fills")

    # --- Step 0: prove the engine ------------------------------------------- #
    print("\n-- Step 0: engine validation (random strategy must lose ~ costs) --")
    print("  [wide symmetric barriers tp=sl=4ATR -> intrabar overshoot negligible]")
    rep_w = run_proof(bars, spec, costs, n_trades=args.n_trades, n_seeds=args.n_seeds,
                      tp_mult=4.0, sl_mult=4.0, max_hold=48, atr_lookback=cfg.labeling.vol.lookback,
                      intrabar=cfg.backtest.intrabar_fill)
    print(f"    gross/trade  = {rep_w.gross_mean:8.3f}  +/- {rep_w.gross_se:.3f}  (t={rep_w.gross_t_stat:+.2f})")
    print(f"    clean gross  = {rep_w.clean_gross_mean:8.3f}  (t={rep_w.clean_gross_t_stat:+.2f})  straddle%={rep_w.straddle_frac*100:.2f}")
    print(f"    cost/trade   = {rep_w.cost_mean:8.3f}   net/trade = {rep_w.net_mean:8.3f}")
    print(f"    -> net ~= -cost ? {abs(rep_w.net_mean + rep_w.cost_mean) < 3*(rep_w.gross_se+1e-9)}")
    print(f"    controls: zero-cost gross={rep_w.zero_cost_gross_mean:8.3f}  LEAK gross={rep_w.leak_gross_mean:8.2f}")
    print(f"    no_positive_edge={rep_w.no_positive_edge}  unbiased={rep_w.unbiased_on_clean_fills}  "
          f"loses={rep_w.loses_money}  leak_detected={rep_w.leak_detected}")
    print(f"    VERDICT (wide): {rep_w.verdict()}")

    print("\n  [tight asymmetric barriers tp=2 sl=1ATR -> realistic intrabar-stop drag]")
    rep_t = run_proof(bars, spec, costs, n_trades=args.n_trades, n_seeds=args.n_seeds,
                      tp_mult=2.0, sl_mult=1.0, max_hold=cfg.labeling.barriers.max_hold_bars,
                      atr_lookback=cfg.labeling.vol.lookback, intrabar=cfg.backtest.intrabar_fill)
    print(f"    gross/trade  = {rep_t.gross_mean:8.3f}  (t={rep_t.gross_t_stat:+.2f})  "
          f"net/trade={rep_t.net_mean:8.3f}  cost/trade={rep_t.cost_mean:.3f}")
    print(f"    no_positive_edge={rep_t.no_positive_edge}  loses={rep_t.loses_money}  "
          f"leak_detected={rep_t.leak_detected}")

    # --- Step 4: dumb baselines --------------------------------------------- #
    print("\n-- Step 4: dumb baselines, net of costs (the bar models must clear) --")
    # Random over many seeds: report the DISTRIBUTION, never one lucky seed.
    import numpy as np
    rnd_nets = []
    for seed in range(args.n_seeds):
        r = bt.run(random_entry_signals(bars, a, n_trades=args.n_trades, seed=seed,
                                        max_hold=cfg.labeling.barriers.max_hold_bars,
                                        warmup=cfg.labeling.vol.lookback))
        rnd_nets.append(r.stats["net_total"])
    rnd_nets = np.array(rnd_nets)
    print(f"  random (2:1, {args.n_seeds} seeds)  net_total mean={rnd_nets.mean():12,.0f}  "
          f"std={rnd_nets.std(ddof=1):11,.0f}  min={rnd_nets.min():12,.0f}  max={rnd_nets.max():12,.0f}")
    print(f"  {'':27s}-> a SINGLE seed can look profitable ({(rnd_nets>0).sum()}/{args.n_seeds} did); "
          f"the mean is the honest number")

    bh = bt.run(buy_and_hold_signals(bars, warmup=cfg.labeling.vol.lookback))
    bo = bt.run(atr_breakout_signals(bars, lookback=20, atr_lookback=cfg.labeling.vol.lookback,
                                     max_hold=cfg.labeling.barriers.max_hold_bars))
    print(_fmt_stats("buy & hold", bh.stats))
    print(_fmt_stats("ATR breakout", bo.stats))
    print("  always-flat        net=0 (no trades, reference)")

    print("\n-- Verdict --")
    print(f"  Engine: {'TRUSTWORTHY' if rep_w.verdict()=='PASS' else 'NOT TRUSTWORTHY'} "
          f"(unbiased + no leakage + loses costs + detects deliberate leak).")
    print("  No model exists yet -> EDGE verdict is N/A this milestone (by design).")
    print("=" * 78)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
