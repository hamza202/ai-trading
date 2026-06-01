"""Per-losing-trade LLM review (SAFE: human-review report, never auto-feeds the backtest).

This is the literal request: hand the SYSTEM's LLM the ACTUAL strategy code + EVERY losing
trade in a window (default 2025–2026, 5m confluence_ha), each with 10 candles before and 10
after, and have IT (not me) classify each loss cause one-by-one and return concrete strategy
modifications. The script only EXTRACTS the trades and price windows; the analysis is the
LLM's (backend/research/llm_analyst.review_losing_trades).

    # see the scope + cost first (no API call):
    .\\.venv\\Scripts\\python.exe scripts\\llm_loss_review.py --dry-run

    # run the real review locally (needs ANTHROPIC_API_KEY in .env; sandbox blocks HTTP):
    .\\.venv\\Scripts\\python.exe scripts\\llm_loss_review.py

Notes / doctrine (CLAUDE.md rule 9): the LLM is NOT in the signal path — its output is a
report for a human to review; every proposed change still goes through the full gate.
DATA SCOPE: this reads the FULL store INCLUDING the lockbox holdout, because 2025–2026 lives
in the 18-month holdout and this is a *descriptive* post-mortem (no model is fit or selected
against these bars). That is stated in the report header so the boundary stays explicit.
"""

from __future__ import annotations

import argparse
import inspect
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from backend.backtest.costs import CostModel  # noqa: E402
from backend.data.parquet_store import ParquetStore  # noqa: E402
from backend.labeling.primary import _confluence_side  # noqa: E402
from backend.labeling.triple_barrier import structure_levels  # noqa: E402
from backend.research.diagnostics import _events_with_levels  # noqa: E402
from backend.research.llm_analyst import DEFAULT_MODEL, review_losing_trades  # noqa: E402
from backend.research.spaces import ResearchSpec  # noqa: E402
from backend.utils.config import effective_costs, load_config  # noqa: E402


def _changelog_text() -> str:
    """If a strategy changelog exists, include it so the LLM is ALWAYS aware of the latest
    modifications we've applied/tested (the user's requirement: a repeat analysis must know
    what changed). Returns '' if absent."""
    p = Path(__file__).resolve().parents[1] / "docs" / "STRATEGY_CHANGES.md"
    if not p.exists():
        return ""
    return ("\n\n## سجل التعديلات المطبّقة/المختبَرة (كن على اطّلاع — لا تقترح ما طُبّق/سقط مسبقًا)\n\n"
            + p.read_text(encoding="utf-8"))


def _strategy_text(spec: ResearchSpec, args) -> str:
    """The EXACT strategy shown to the LLM: prose params + real source of the entry rule
    and the structure-based SL/TP. No paraphrase of the logic — the code is the ground truth.
    Plus the changelog of modifications already applied/tested, so a repeat analysis is aware."""
    return (
        f"# الاستراتيجية: {spec.primary}  (الفريم {spec.timeframe})\n\n"
        "## المعاملات الفعلية المستخدمة في توليد هذه الصفقات\n"
        f"- قاعدة الدخول: confluence_ha — نقاط التقاء + تأكيد شمعة Heikin-Ashi باتجاه الصفقة.\n"
        f"- تركيز التحليل: جودة صفقات 5m (تقليل المطاردة ورفع جودة موقع الدخول، لا زيادة عدد الصفقات).\n"
        f"  عتبة النقاط score_threshold = {args.score_threshold}، حد الحجم vol_z_min = {args.vol_z_min}.\n"
        f"- مجموعة الميزات: {spec.feature_set_name}.\n"
        f"- الوقف/الهدف: هيكلي (structure) — الوقف خلف أدنى/أعلى آخر swing_lookback=20 شمعة "
        f"ناقص/زائد وسادة buffer=0.3×ATR، والهدف = rr×المخاطرة، rr = {spec.rr}.\n"
        f"- أقصى مدة احتفاظ max_hold = {args.max_hold} شمعة (وإلا خروج بالمهلة timeout).\n"
        f"- التكلفة: سبريد ثابت ~20 نقطة + انزلاق على فتحتين (الدخول والخروج)، تُخصم من كل صفقة.\n"
        f"- قاعدة الفصل: عند ضرب الوقف والهدف في نفس الشمعة، يُحتسب الوقف (محافظ).\n\n"
        "## كود قاعدة الدخول (المرآة السببية لما يولّد الصفقات — نفس النقاط والعتبة)\n"
        "```python\n" + inspect.getsource(_confluence_side) + "```\n\n"
        "## كود بناء الوقف/الهدف الهيكلي (يُستهلك لكل صفقة)\n"
        "```python\n" + inspect.getsource(structure_levels) + "```\n"
        + _changelog_text()
    )


def _build_records(bars, spec, costs, s, *, before, after, start, end, max_hold, atr_lookback):
    """Reconstruct every trade exactly as the backtester does, then return the records for
    the LOSING trades whose ENTRY falls in [start, end], each with candle windows + facts."""
    bars = bars.reset_index(drop=True)
    ev, feats, a = _events_with_levels(bars, spec, atr_lookback)
    if ev.empty:
        return [], {"events": 0}

    n = len(bars)
    o = bars["open"].to_numpy(float); high = bars["high"].to_numpy(float)
    low = bars["low"].to_numpy(float); close = bars["close"].to_numpy(float)
    spread = bars["spread_points"].to_numpy(float)
    t = pd.to_datetime(bars["time_utc"], utc=True)
    cm = CostModel(costs, s)

    def fcol(name):
        return feats[name].to_numpy(float) if name in feats.columns else np.full(n, np.nan)
    regime = fcol("regime_code"); rsi = fcol("mom_rsi"); atrz = fcol("regime_atr_z")
    sess_cols = [c for c in ("session_london", "session_overlap", "session_newyork", "session_asia")
                 if c in feats.columns]

    def candle(i):  # compact [o,h,l,c] rounded; the LLM reads price action from these
        return [round(float(o[i]), 2), round(float(high[i]), 2),
                round(float(low[i]), 2), round(float(close[i]), 2)]

    start_ts = pd.Timestamp(start, tz="UTC"); end_ts = pd.Timestamp(end, tz="UTC")
    recs: list[dict] = []
    n_losers = n_all = 0
    years: dict = {}
    for r in ev.itertuples():
        ei, side, tp, sl = int(r.entry_idx), int(r.side), float(r.tp_level), float(r.sl_level)
        if ei <= before or ei >= n - 1 or not (np.isfinite(tp) and np.isfinite(sl)):
            continue
        entry = close[ei]
        R = abs(entry - sl)
        if R <= 0:
            continue
        scan_end = min(ei + max_hold, n - 1)
        exit_idx, outcome, exit_price = scan_end, "timeout", close[scan_end]
        for i in range(ei + 1, scan_end + 1):
            sl_hit = low[i] <= sl if side > 0 else high[i] >= sl
            tp_hit = high[i] >= tp if side > 0 else low[i] <= tp
            if sl_hit:
                exit_idx, outcome, exit_price = i, "sl", sl; break
            if tp_hit:
                exit_idx, outcome, exit_price = i, "tp", tp; break
        gross = (exit_price - entry) * side * s.contract_size
        cost = cm.per_fill_cash(1.0, spread[ei]) + cm.per_fill_cash(1.0, spread[exit_idx])
        net = gross - cost
        n_all += 1
        entry_ts = t.iloc[ei]
        if net >= 0 or not (start_ts <= entry_ts <= end_ts):
            continue
        # MFE/MAE up to exit (in R units) — measured fact, not a conclusion
        seg = slice(ei + 1, exit_idx + 1)
        if exit_idx > ei:
            if side > 0:
                mfe = (high[seg].max() - entry) / R; mae = (entry - low[seg].min()) / R
            else:
                mfe = (entry - low[seg].min()) / R; mae = (high[seg].max() - entry) / R
        else:
            mfe = mae = 0.0
        pre_move_R = (close[ei] - close[ei - before]) * side / R  # how much already moved pre-entry
        n_losers += 1
        years[entry_ts.year] = years.get(entry_ts.year, 0) + 1
        recs.append({
            "id": ei,
            "time": entry_ts.isoformat(),
            "side": "LONG" if side > 0 else "SHORT",
            "entry": round(entry, 2), "sl": round(sl, 2), "tp": round(tp, 2),
            "rr": spec.rr, "risk_usd_per_R": round(R * s.contract_size, 1),
            "outcome": outcome, "net_usd": round(net, 1),
            "bars_held": exit_idx - ei, "exit_offset": exit_idx - ei,
            "mfe_R": round(float(mfe), 2), "mae_R": round(float(mae), 2),
            "reached_1R": bool(mfe >= 1.0),
            "preentry_move_R": round(float(pre_move_R), 2),
            "spread_entry": round(float(spread[ei]), 1), "spread_exit": round(float(spread[exit_idx]), 1),
            "regime": {0: "range", 1: "trend", 2: "highvol"}.get(
                int(regime[ei]) if np.isfinite(regime[ei]) else -1, "na"),
            "session": next((c.replace("session_", "") for c in sess_cols
                             if feats[c].to_numpy(float)[ei] > 0), "none"),
            "rsi": round(float(rsi[ei]), 1) if np.isfinite(rsi[ei]) else None,
            "atr_z": round(float(atrz[ei]), 2) if np.isfinite(atrz[ei]) else None,
            "candles_before": [candle(i) for i in range(ei - before, ei + 1)],  # incl. entry bar
            "candles_after": [candle(i) for i in range(ei + 1, min(ei + after, n - 1) + 1)],
        })
    meta = {"events": int(len(ev)), "resolvable": n_all, "losers_in_window": n_losers,
            "by_year": dict(sorted(years.items()))}
    return recs, meta


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tf", default="5m")
    ap.add_argument("--primary", default="confluence_ha")
    ap.add_argument("--features", default="lean+ctx+vwap")
    ap.add_argument("--barrier", default="structure", choices=["atr", "structure", "event"])
    ap.add_argument("--rr", type=float, default=2.0)
    ap.add_argument("--max-hold", type=int, default=24)
    ap.add_argument("--score-threshold", type=float, default=0.85)
    ap.add_argument("--vol-z-min", type=float, default=1.0)
    ap.add_argument("--before", type=int, default=10)
    ap.add_argument("--after", type=int, default=10)
    ap.add_argument("--start", default="2025-01-01")
    ap.add_argument("--end", default="2026-12-31")
    ap.add_argument("--max-trades", type=int, default=0, help="cap losers sent (0 = all)")
    ap.add_argument("--batch-size", type=int, default=30)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--config-dir", default="config_hist")
    ap.add_argument("--out", default=None)
    ap.add_argument("--dry-run", action="store_true", help="extract + estimate only; no API call")
    args = ap.parse_args()

    cfg, syms = load_config(args.config_dir)
    s = syms.get(); costs = effective_costs(cfg, s); al = cfg.labeling.vol.lookback
    store = ParquetStore(cfg.storage.root)
    # FULL series (incl. holdout) — descriptive post-mortem only; see module docstring.
    bars = store.read(s.name, args.tf)
    if bars.empty:
        print(f"no stored bars for {s.name} {args.tf} under {cfg.storage.root}"); return 1
    rng = pd.to_datetime(bars["time_utc"], utc=True)
    print(f"loaded {len(bars):,} {args.tf} bars  [{rng.min()} .. {rng.max()}]")

    # confluence_ha.primary_kwargs() == {} -> the generator uses the code defaults
    # (score_threshold=0.85, vol_z_min=1.0), which is exactly what _strategy_text reports.
    spec = ResearchSpec(timeframe=args.tf, primary=args.primary, feature_set_name=args.features,
                        tp=2.0, sl=1.0, max_hold=args.max_hold, threshold_quantile=0.85,
                        barrier_mode=args.barrier, rr=args.rr)
    recs, meta = _build_records(bars, spec, costs, s, before=args.before, after=args.after,
                                start=args.start, end=args.end, max_hold=args.max_hold,
                                atr_lookback=al)
    print(f"events={meta['events']:,}  resolvable={meta.get('resolvable', 0):,}  "
          f"losers in [{args.start}..{args.end}]={meta['losers_in_window']:,}")
    print(f"by year: {meta['by_year']}")
    if not recs:
        print("no losing trades in the window — nothing to review."); return 1

    if args.max_trades and len(recs) > args.max_trades:
        print(f"capping to first {args.max_trades} losers (of {len(recs)}) per --max-trades")
        recs = recs[:args.max_trades]

    strat = _strategy_text(spec, args)
    n_batches = max(1, (len(recs) + args.batch_size - 1) // args.batch_size)
    approx_chars = len(json.dumps({"trades": recs}, ensure_ascii=False, default=float)) + len(strat) * n_batches
    approx_tokens = approx_chars // 4
    print(f"\nstrategy code: {len(strat):,} chars   trades payload across {n_batches} batches")
    print(f"~input tokens (rough, pre-cache): {approx_tokens:,}  | model: {args.model}")
    print("note: strategy+instructions are CACHED across batches, so real cost is well below this.")

    if args.dry_run:
        sample = Path("storage") / f"loss_review_sample_{args.tf}_{args.primary}.json"
        sample.parent.mkdir(parents=True, exist_ok=True)
        sample.write_text(json.dumps(
            {"strategy_text_preview": strat[:1200], "n_losers": len(recs),
             "meta": meta, "first_trades": recs[:3]},
            ensure_ascii=False, indent=2, default=float), encoding="utf-8")
        print(f"\n[dry-run] wrote a payload sample -> {sample}")
        print("[dry-run] no API call made. Re-run WITHOUT --dry-run (locally) to do the review.")
        return 0

    def progress(done, total, n_class, usage):
        pct = int(round(100.0 * done / max(1, total)))
        print(f"  progress~{pct:3d}%  batch {done}/{total}  classified={n_class}  "
              f"usage(in/out/cacheR)={usage.get('input_tokens',0)}/{usage.get('output_tokens',0)}/"
              f"{usage.get('cache_read_input_tokens',0)}")

    print(f"\nsending {len(recs)} losing trades to {args.model} (offline, human-review only)...")
    result = review_losing_trades(strat, recs, batch_size=args.batch_size, model=args.model,
                                  classify_max_tokens=8000, progress=progress)
    n_classified = len(result["per_trade"])
    if n_classified < len(recs):  # no silent caps: surface any trades a batch failed to classify
        print(f"WARNING: {len(recs) - n_classified} of {len(recs)} trades were not classified "
              f"(batch truncation/parse fail). Counts cover {n_classified} trades.")

    out = Path(args.out) if args.out else Path("docs/reports") / f"llm-loss-review-{args.tf}-{args.primary}.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    header = (
        f"# مراجعة الصفقات الخاسرة فرديًّا عبر LLM — {spec.label()}\n\n"
        f"> Model: {result['model']} | losers reviewed: {len(recs)} | batches: {result['n_batches']} "
        f"| usage: {result['usage']}\n"
        f"> Window: {args.start} → {args.end} | candles: {args.before} before / {args.after} after\n"
        f"> النطاق: قُرئت السلسلة الكاملة *بما فيها* lockbox holdout — مراجعة وصفية فقط، لا يُدرَّب ولا "
        f"يُختار أي نموذج على هذه الشموع.\n"
        f"> SAFE: human-review only — every proposed change still goes through the full gate.\n\n"
        f"**توزيع الأسباب (من تصنيف الـLLM):** {result['counts']}\n\n---\n\n")
    out.write_text(header + result["report"], encoding="utf-8")
    per = Path("storage") / f"loss_review_pertrade_{args.tf}_{args.primary}.json"
    per.write_text(json.dumps(result["per_trade"], ensure_ascii=False, indent=2, default=float),
                   encoding="utf-8")
    print(f"\nwrote report   -> {out}")
    print(f"wrote per-trade -> {per}")
    print(f"loss breakdown: {result['counts']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
