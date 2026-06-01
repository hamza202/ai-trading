"""Continuous (champion-challenger) training of the AI — toward the best HONEST result.

One run = one training iteration: it runs the new-data research round through the full
gate (purged CV → walk-forward → DSR/PBO → one-shot lockbox confirmation). A challenger
becomes the new CHAMPION and its bundle is saved ONLY if it is lockbox-confirmed AND
beats the stored champion's holdout net. Otherwise the champion is kept and the iteration
honestly logs 'no improvement'. This makes 'train forever' safe: it cannot overfit itself
into deployment — promotion requires genuine out-of-sample improvement.

Run it repeatedly (after refreshing data) — e.g. Windows Task Scheduler, weekly:
    .\\.venv\\Scripts\\python.exe scripts\\pull_history.py --timeframes 15m 5m
    .\\.venv\\Scripts\\python.exe scripts\\fetch_fundamentals.py
    .\\.venv\\Scripts\\python.exe scripts\\continuous_train.py --round 17

Without NEW data (fundamentals/calendar ingested) it will keep reporting 'no improvement'
— honestly, because OHLCV signal is exhausted. With new signal it has a real chance.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from backend.data.parquet_store import ParquetStore  # noqa: E402
from backend.labeling.triple_barrier import BarrierConfig  # noqa: E402
from backend.models.train import train_meta_model  # noqa: E402
from backend.research.lockbox import Lockbox  # noqa: E402
from backend.research.loop import run_research_loop  # noqa: E402
from backend.research.spaces import round_specs  # noqa: E402
from backend.utils.config import effective_costs, load_config  # noqa: E402
from backend.utils.settings import get_settings  # noqa: E402


# 1m is never a STANDALONE champion: per the plan it is an execution timeframe inside a
# higher-timeframe bias (15m chooses the setup, 5m the entry, 1m only the fill). Promoting a
# 1m model on its own would invite the exact cost-eaten over-trading we set out to avoid.
_NO_STANDALONE = {"1m"}


def _champ_path(root: str, tf: str) -> Path:
    return Path(root) / f"champion_{tf}.json"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--round", type=int, default=17)
    ap.add_argument("--holdout-months", type=int, default=6)
    ap.add_argument("--root", default="storage/research_lowtf")
    args = ap.parse_args()

    report = run_research_loop(rounds=[args.round], holdout_months=args.holdout_months, root=args.root)
    print("\n" + report.render())

    if report.status != "EDGE_CONFIRMED" or not report.best:
        print("\n=> no challenger passed the gate; all champions unchanged.")
        return 0

    spec = next((s for s in round_specs(args.round) if s.label() == report.best["label"]), None)
    if spec is None:
        print("could not resolve winning spec; not saving."); return 1
    tf = spec.timeframe

    # Per-timeframe champion: a challenger only competes against the champion of ITS OWN
    # timeframe, and is promoted only if it beats that champion's holdout net (not win rate).
    if tf in _NO_STANDALONE:
        print(f"\n=> challenger is {tf}, which is execution-only — never a standalone champion. "
              f"Use it inside a higher-timeframe bias, not promoted on its own. No change.")
        return 0

    champ_path = _champ_path(args.root, tf)
    champ = json.loads(champ_path.read_text()) if champ_path.exists() else None
    prev_net = champ["holdout_net"] if champ else 0.0
    print(f"\ncurrent {tf} champion: " + (f"{champ['label']} holdout_net={prev_net:.1f}" if champ else "(none)"))

    cand_net = report.best["holdout"]["net_mean"]
    if cand_net <= prev_net:
        print(f"=> challenger holdout net {cand_net:.1f} <= {tf} champion {prev_net:.1f}; champion kept.")
        return 0

    # New champion for this timeframe — train the deployable bundle on research data and save it.
    cfg, syms = load_config(); sym = syms.get(); costs = effective_costs(cfg, sym)
    store = ParquetStore(cfg.storage.root)
    lb = Lockbox.load_or_create(store, sym.name, timeframes=cfg.timeframes, root=args.root)
    bars = lb.research_bars(tf)
    bcfg = BarrierConfig(spec.tp, spec.sl, spec.max_hold)
    bundle, _ = train_meta_model(
        bars, sym, costs, primary_kind=spec.primary, feature_subset=spec.features(),
        barrier_cfg=bcfg, barrier_mode=spec.barrier_mode, rr=spec.rr,
        event_filter=spec.event_filter(), primary_kwargs=spec.primary_kwargs(),
        timeframe=tf, atr_lookback=cfg.labeling.vol.lookback,
    )
    if bundle is not None:
        path = bundle.save(get_settings().model_dir)
        champ_path.write_text(json.dumps({"label": spec.label(), "timeframe": tf,
                                          "holdout_net": cand_net, "dsr": report.best["dsr"]}, indent=2))
        print(f"\n=> PROMOTED new {tf} champion: {spec.label()}  (holdout net {cand_net:.1f})")
        print(f"   saved bundle -> {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
