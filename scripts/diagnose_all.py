"""Run the loss post-mortem across ALL strategies and aggregate where (if anywhere) a
GROSS edge exists — by strategy, by regime, by session. The output is the evidence base
for designing a synthesized entry rule (which signal, in which regime/session, which side).

    .\\.venv\\Scripts\\python.exe scripts\\diagnose_all.py

Research data only (never the holdout). Gross = before costs (does the entry predict
direction at all?); net = after costs (is it tradeable?).
"""

from __future__ import annotations

import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from backend.data.parquet_store import ParquetStore  # noqa: E402
from backend.research.diagnostics import analyze_strategy  # noqa: E402
from backend.research.lockbox import Lockbox  # noqa: E402
from backend.research.spaces import ResearchSpec  # noqa: E402
from backend.utils.config import effective_costs, load_config  # noqa: E402

STRATEGIES = ["breakout", "trend", "bos", "sweep", "pullback", "ema_stoch", "bb_rsi",
              "liq_grab", "ob_fvg", "confluence", "rsi_revert", "vwap_revert",
              "supertrend_adx", "wae_squeeze"]
TFS = ["5m", "15m"]


def main() -> int:
    cfg, syms = load_config()
    s = syms.get()
    costs = effective_costs(cfg, s)
    store = ParquetStore(cfg.storage.root)
    lb = Lockbox.load_or_create(store, s.name, timeframes=cfg.timeframes, root="storage/research_lowtf")
    al = cfg.labeling.vol.lookback

    regime_acc: dict = defaultdict(lambda: [0, 0.0, 0.0])  # n, sum_gross, sum_net
    session_acc: dict = defaultdict(lambda: [0, 0.0, 0.0])
    print(f"{'strategy':16s} {'tf':4s} {'n':>6s} {'win':>5s} {'gross':>7s} {'net':>7s}  dominant diagnosis")
    rows = []
    for tf in TFS:
        bars = lb.research_bars(tf)
        for prim in STRATEGIES:
            spec = ResearchSpec(timeframe=tf, primary=prim, feature_set_name="lean+ctx+vwap",
                                tp=2.0, sl=1.0, max_hold=24, threshold_quantile=0.85,
                                barrier_mode="structure", rr=2.0)
            try:
                r = analyze_strategy(bars, spec, costs, s, atr_lookback=al, max_hold=24)
            except Exception as e:  # noqa: BLE001
                print(f"{prim:16s} {tf:4s}  ERROR {str(e)[:40]}")
                continue
            if "error" in r:
                print(f"{prim:16s} {tf:4s}  {r['error']}")
                continue
            dx = r["diagnosis"][0].split(":")[0]
            print(f"{prim:16s} {tf:4s} {r['n_trades']:6d} {r['win_rate']:.3f} "
                  f"{r['avg_gross']:7.1f} {r['avg_net']:7.1f}  {dx}")
            rows.append((prim, tf, r))
            for reg, st in r["by_regime"].items():
                a = regime_acc[reg]; a[0] += st["n"]; a[1] += st["gross_mean"] * st["n"]; a[2] += st["net_mean"] * st["n"]
            for ses, st in r["by_session"].items():
                a = session_acc[ses]; a[0] += st["n"]; a[1] += st["gross_mean"] * st["n"]; a[2] += st["net_mean"] * st["n"]

    def _show(title, acc, keymap=None):
        print(f"\n=== aggregate GROSS/NET by {title} (across all strategies, trade-weighted) ===")
        for k in sorted(acc, key=lambda k: -(acc[k][1] / max(acc[k][0], 1))):
            n, sg, sn = acc[k]
            label = keymap.get(k, k) if keymap else k
            print(f"  {label:18s} n={n:>7d}  gross/trade={sg/max(n,1):7.2f}  net/trade={sn/max(n,1):7.2f}")

    _show("REGIME", regime_acc, {"0.0": "ranging", "1.0": "trending", "2.0": "high-vol", "nan": "unknown"})
    _show("SESSION", session_acc)

    best = max(rows, key=lambda x: x[2]["avg_gross"]) if rows else None
    if best:
        print(f"\nbest GROSS strategy: {best[0]}/{best[1]} gross/trade={best[2]['avg_gross']} "
              f"(net={best[2]['avg_net']}, win={best[2]['win_rate']})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
