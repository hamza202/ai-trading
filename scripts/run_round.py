"""Run ONE research round through the full honest gate on a chosen config, printing every
spec's verdict (PROMOTE / reject[stage] + reason) so each hypothesis's fate is visible.

Used to test the round-19 LLM-loss-review modifications on the deep history:

    .\\.venv\\Scripts\\python.exe scripts\\run_round.py --round 19 --config-dir config_hist --root storage/research_hist

The gate = purged-CV (AUC) -> walk-forward (cost-aware OOS net, fold-consistency, calibration)
-> DSR/PBO -> ONE lockbox confirmation. On config_hist the lockbox split is 2024-11-15, so
the in-research walk-forward trains/tests on 2004->2024 (LLM-unseen) and the lockbox confirms
on 2025-2026 (the window the LLM read — supporting, not pristine). EDGE_CONFIRMED requires
BOTH, so a mod cannot pass on the informed holdout alone.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from backend.research.loop import run_research_loop  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--round", type=int, required=True)
    ap.add_argument("--config-dir", default="config_hist")
    ap.add_argument("--root", default="storage/research_hist")
    ap.add_argument("--holdout-months", type=int, default=18)
    args = ap.parse_args()

    report = run_research_loop(rounds=[args.round], config_dir=args.config_dir,
                               root=args.root, holdout_months=args.holdout_months, log=print)
    print("\n" + report.render())
    if report.status != "EDGE_CONFIRMED" and report.closest:
        print("\nclosest in-research misses (net/trade OOS, why stopped):")
        for c in report.closest[:12]:
            net = c.get("net_mean")
            print(f"  {c['label']}")
            print(f"      net={'n/a' if net is None else round(net,1)}  stopped: {c['reason']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
