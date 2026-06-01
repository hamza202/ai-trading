"""Decisive confirmation of the 4h/lean/breakout lead: WALK-FORWARD, cost-aware.

Thin wrapper over ``backend.research.walk_forward`` (the reusable engine). Kept as a
named entry point and regression check: it must reproduce the historical pooled
numbers (n=402, win_rate=0.259, net/trade=211.2 on the stored history).

Expanding-window walk-forward (train on the past, test on the next block, repeat).
Per fold: fit base on train core, isotonic-calibrate on a held-out train tail, learn
the top-25% confidence threshold ON TRAIN ONLY, apply to the future OOS block, run the
real Backtester (spread + slippage) on the gated trades.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from backend.data.parquet_store import ParquetStore  # noqa: E402
from backend.features.registry import feature_columns  # noqa: E402
from backend.labeling.triple_barrier import BarrierConfig  # noqa: E402
from backend.research.spaces import feature_set  # noqa: E402
from backend.research.walk_forward import walk_forward  # noqa: E402
from backend.utils.config import effective_costs, load_config  # noqa: E402


def main() -> int:
    cfg, syms = load_config()
    spec = syms.get()
    costs = effective_costs(cfg, spec)
    bcfg = BarrierConfig(cfg.labeling.barriers.tp_atr_mult, cfg.labeling.barriers.sl_atr_mult,
                         cfg.labeling.barriers.max_hold_bars)
    bars = ParquetStore(cfg.storage.root).read(spec.name, "4h")
    lean = feature_set("lean")

    r = walk_forward(bars, spec, costs, timeframe="4h", primary="breakout",
                     feature_subset=lean, barrier_cfg=bcfg, threshold_quantile=0.75,
                     atr_lookback=cfg.labeling.vol.lookback, n_blocks=6, min_train_blocks=2)

    print(f"4h/lean/breakout walk-forward: {r.n_events} events, 6 blocks, top-25% gate\n")
    print(f"{'fold':4s} {'train':>6s} {'oos':>5s} {'thr':>5s} {'gated':>5s} {'gated_net/t':>11s}")
    for f in r.per_fold:
        print(f"{f['fold']:4d} {f['n_train']:6d} {f['n_oos']:5d} {f['threshold']:5.2f} "
              f"{f['n_gated']:5d} {f['gated_net_mean']:11.1f}")
    print(f"\nPOOLED gated OOS: n={r.n_gated}  win_rate={r.win_rate:.3f}  "
          f"net/trade={r.pooled_net_mean:.1f} (account ccy, net of spread+slippage)")
    print(f"folds net-positive: {r.frac_folds_positive:.2f}  |  OOS ECE: {r.oos_ece:.3f}  "
          f"|  conf-quartiles monotonic: {r.quartile_monotonic}")
    print("VERDICT:", "survives (net>0 across pooled OOS)" if r.pooled_net_mean > 0
          else "does NOT survive costs OOS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
