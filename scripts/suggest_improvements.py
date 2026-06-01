"""Diagnose -> SUGGEST: run the loss post-mortem on each strategy and print the bounded
next experiment the system recommends (Phase 5). Closes the loop the user asked for —
"a watcher that finds WHY trades lose, then proposes a fix" — without curve-fitting:
every suggested config still has to clear the full gate before it can be promoted.

    .\\.venv\\Scripts\\python.exe scripts\\suggest_improvements.py
    .\\.venv\\Scripts\\python.exe scripts\\suggest_improvements.py --tf 5m --primary confluence

Writes a Markdown report under docs/reports/ and prints a one-line-per-strategy summary.
Research data only (never the holdout)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from backend.data.parquet_store import ParquetStore  # noqa: E402
from backend.research.diagnostics import analyze_strategy  # noqa: E402
from backend.research.lockbox import Lockbox  # noqa: E402
from backend.research.spaces import ResearchSpec  # noqa: E402
from backend.research.suggestions import render_suggestions, suggest  # noqa: E402
from backend.utils.config import effective_costs, load_config  # noqa: E402

_DEFAULT_STRATEGIES = ["breakout", "trend", "bos", "sweep", "pullback", "confluence",
                       "ema_stoch", "rsi_revert", "vwap_revert", "wae_squeeze", "synth"]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tf", nargs="+", default=["5m", "15m"])
    ap.add_argument("--primary", nargs="+", default=None, help="default: a broad strategy set")
    ap.add_argument("--features", default="lean+ctx+vwap")
    ap.add_argument("--barrier", default="structure", choices=["atr", "structure", "event"])
    ap.add_argument("--rr", type=float, default=2.0)
    ap.add_argument("--root", default="storage/research_lowtf")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    prims = args.primary or _DEFAULT_STRATEGIES
    cfg, syms = load_config()
    s = syms.get()
    costs = effective_costs(cfg, s)
    store = ParquetStore(cfg.storage.root)
    lb = Lockbox.load_or_create(store, s.name, timeframes=cfg.timeframes, root=args.root)
    al = cfg.labeling.vol.lookback

    sections: list[str] = []
    print(f"{'strategy':16s} {'tf':4s} {'decision':10s}  next step")
    for tf in args.tf:
        bars = lb.research_bars(tf)
        for prim in prims:
            spec = ResearchSpec(timeframe=tf, primary=prim, feature_set_name=args.features,
                                tp=2.0, sl=1.0, max_hold=24, threshold_quantile=0.85,
                                barrier_mode=args.barrier, rr=args.rr)
            try:
                rep = analyze_strategy(bars, spec, costs, s, atr_lookback=al, max_hold=24)
            except Exception as e:  # noqa: BLE001
                print(f"{prim:16s} {tf:4s}  ERROR {str(e)[:40]}")
                continue
            sg = suggest(rep, spec)
            head = sg[0]
            print(f"{prim:16s} {tf:4s} {head.decision:10s}  [{head.failure}] {head.action[:60]}")
            sections.append(render_suggestions(spec, rep, sg))

    report = "# Strategy improvement suggestions\n\n" + "\n\n---\n\n".join(sections)
    out = Path(args.out) if args.out else Path("docs/reports") / f"suggestions-{'-'.join(args.tf)}.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(report, encoding="utf-8")
    print(f"\nwrote report -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
