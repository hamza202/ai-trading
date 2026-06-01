"""Self-improvement pass: resolve emitted-signal outcomes, report live calibration
drift, and optionally retrain+recalibrate.

    .\\.venv\\Scripts\\python.exe scripts\\self_improve.py --timeframe 1h [--retrain]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from backend.api.store import SignalStore  # noqa: E402
from backend.data.parquet_store import ParquetStore  # noqa: E402
from backend.labeling.triple_barrier import BarrierConfig  # noqa: E402
from backend.models.train import train_meta_model  # noqa: E402
from backend.selfimprove.monitor import live_calibration, resolve_signal_outcome  # noqa: E402
from backend.utils.config import effective_costs, load_config  # noqa: E402
from backend.utils.settings import get_settings  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--timeframe", default="1h")
    ap.add_argument("--retrain", action="store_true")
    args = ap.parse_args()

    cfg, syms = load_config()
    spec = syms.get()
    store = ParquetStore(cfg.storage.root)
    sig_store = SignalStore(cfg.storage.root)
    bars = store.read(spec.name, args.timeframe)

    signals = sig_store.read_signals()
    resolved = []
    for s in signals:
        out = resolve_signal_outcome(bars, s, max_hold=cfg.labeling.barriers.max_hold_bars)
        if out:
            sig_store.append_outcome(s["no_repaint_hash"], out)
            resolved.append(out)
    print(f"resolved {len(resolved)} of {len(signals)} logged signals")
    print("live calibration:", json.dumps(live_calibration(resolved), indent=2, default=str))

    if args.retrain:
        costs = effective_costs(cfg, spec)
        bcfg = BarrierConfig(cfg.labeling.barriers.tp_atr_mult, cfg.labeling.barriers.sl_atr_mult,
                             cfg.labeling.barriers.max_hold_bars)
        bundle, report = train_meta_model(bars, spec, costs, barrier_cfg=bcfg)
        print("retrain verdict:", report.get("verdict"))
        if bundle is not None:
            bundle.save(get_settings().model_dir)
            print("recalibrated + saved")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
