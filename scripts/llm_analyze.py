"""Offline LLM analysis of a strategy's losses (SAFE: produces a human-review report, never
auto-feeds the backtest). Gathers the DETERMINISTIC diagnosis + bounded suggestions + a
sample of losing trades, sends them to Claude (locally, via ANTHROPIC_API_KEY in .env), and
writes an Arabic Markdown report for you to review. You then approve which hypotheses to
test — and they go through the full gate like any other trial.

    .\\.venv\\Scripts\\python.exe scripts\\llm_analyze.py --tf 15m --primary confluence
    .\\.venv\\Scripts\\python.exe scripts\\llm_analyze.py --tf 5m --primary confluence --model claude-sonnet-4-6

Runs locally only (sandbox blocks outbound HTTP). The LLM is NOT in the signal path."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from backend.data.parquet_store import ParquetStore  # noqa: E402
from backend.research.diagnostics import analyze_strategy  # noqa: E402
from backend.research.lockbox import Lockbox  # noqa: E402
from backend.research.llm_analyst import DEFAULT_MODEL, analyze  # noqa: E402
from backend.research.spaces import ResearchSpec  # noqa: E402
from backend.research.suggestions import suggest  # noqa: E402
from backend.utils.config import effective_costs, load_config  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tf", default="15m")
    ap.add_argument("--primary", default="confluence")
    ap.add_argument("--features", default="lean+ctx+vwap")
    ap.add_argument("--barrier", default="structure", choices=["atr", "structure", "event"])
    ap.add_argument("--rr", type=float, default=2.0)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--root", default="storage/research_lowtf")
    ap.add_argument("--config-dir", default="config")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    cfg, syms = load_config(args.config_dir)
    s = syms.get(); costs = effective_costs(cfg, s); al = cfg.labeling.vol.lookback
    store = ParquetStore(cfg.storage.root)
    lb = Lockbox.load_or_create(store, s.name, timeframes=cfg.timeframes, root=args.root)
    bars = lb.research_bars(args.tf)

    spec = ResearchSpec(timeframe=args.tf, primary=args.primary, feature_set_name=args.features,
                        tp=2.0, sl=1.0, max_hold=24, threshold_quantile=0.85,
                        barrier_mode=args.barrier, rr=args.rr)
    rep = analyze_strategy(bars, spec, costs, s, atr_lookback=al, max_hold=24)
    if "error" in rep:
        print(f"diagnostics error: {rep['error']}"); return 1
    sugg = [x.to_dict() for x in suggest(rep, spec)]

    # The model gets the deterministic aggregates (incl. by_regime / by_session / outcomes /
    # MFE-MAE that analyze_strategy already computed) + the bounded suggestions — the ground
    # truth — not the raw trade log. Aggregates are the honest, leak-free summary to reason over.
    print(f"sending diagnosis of {spec.label()} to {args.model} (offline, human-review only)...")
    result = analyze(rep, suggestions=sugg, label=spec.label(), model=args.model)

    out = Path(args.out) if args.out else Path("docs/reports") / f"llm-analysis-{args.tf}-{args.primary}.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    header = (f"# LLM loss analysis — {spec.label()}\n\n"
              f"> Model: {result['model']} | usage: {result['usage']}\n"
              f"> SAFE: human-review only — no auto-promotion. Approve hypotheses, then test via the gate.\n\n")
    out.write_text(header + result["text"], encoding="utf-8")
    print(f"\nwrote report -> {out}\n")
    print(result["text"][:1500])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
