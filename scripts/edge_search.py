"""Honest edge search: does ANY {feature-set x primary x timeframe} combo show a
real out-of-sample edge? Guided by the grouped ablation (fusion features diluted
AUC; momentum was the only positive contributor).

We report ALL combos (not just the best) so multiple-testing is visible — picking
the max-AUC combo here is a LEAD to validate on fresh data, never a deployable claim.
Edge requires: purged-CV AUC clearly > 0.5, AND monotonic confidence quartiles
(top net/trade > bottom AND win-rate ordering), AND model-gated net > take-all, OOS.

    .\\.venv\\Scripts\\python.exe scripts\\edge_search.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from backend.data.parquet_store import ParquetStore  # noqa: E402
from backend.features.registry import feature_columns  # noqa: E402
from backend.labeling.triple_barrier import BarrierConfig  # noqa: E402
from backend.models.train import train_meta_model  # noqa: E402
from backend.utils.config import effective_costs, load_config  # noqa: E402

ALL = feature_columns()


def _is(c: str, *prefixes: str) -> bool:
    return any(c.startswith(p) for p in prefixes)


LEGACY = [c for c in ALL if not (_is(c, "trend_", "mom_", "volx_", "pa_", "htf_")
                                  or c in {"smc_equal_highs", "smc_equal_lows", "liq_fake_breakout"})]
MOM = [c for c in ALL if c.startswith("mom_")]
MTF = [c for c in ALL if c.startswith("htf_")]
SMCX = ["smc_equal_highs", "smc_equal_lows", "liq_fake_breakout"]

SETS = {
    "full": ALL,
    "legacy": LEGACY,
    "legacy+mom": LEGACY + MOM,
    "lean(+mom+mtf+smcx)": LEGACY + MOM + MTF + SMCX,
}
PRIMARIES = ["breakout", "trend", "bos", "sweep"]
TIMEFRAMES = ["4h", "1h", "15m"]


def main() -> int:
    cfg, syms = load_config()
    spec = syms.get()
    costs = effective_costs(cfg, spec)
    store = ParquetStore(cfg.storage.root)
    bcfg = BarrierConfig(cfg.labeling.barriers.tp_atr_mult, cfg.labeling.barriers.sl_atr_mult,
                         cfg.labeling.barriers.max_hold_bars)

    rows = []
    for tf in TIMEFRAMES:
        bars = store.read(spec.name, tf)
        for setname, cols in SETS.items():
            for prim in PRIMARIES:
                try:
                    _, rep = train_meta_model(
                        bars, spec, costs, primary_kind=prim, model="gbm", barrier_cfg=bcfg,
                        threshold=0.55, atr_lookback=cfg.labeling.vol.lookback, timeframe=tf,
                        feature_subset=cols,
                    )
                except Exception as e:
                    rows.append({"tf": tf, "set": setname, "primary": prim, "err": str(e)[:30]})
                    continue
                if "error" in rep:
                    rows.append({"tf": tf, "set": setname, "primary": prim, "n": rep.get("n_events"),
                                 "cv_auc": None, "verdict": "too few events"})
                    continue
                q = rep.get("edge", {}).get("by_quartile", [])
                mono = bool(q and q[-1]["net_mean"] > q[0]["net_mean"] and q[-1]["win_rate"] > q[0]["win_rate"])
                edge = rep.get("edge", {})
                rows.append({
                    "tf": tf, "set": setname, "primary": prim,
                    "n": rep.get("n_events"),
                    "cv_auc": round(rep.get("purged_cv", {}).get("auc", float("nan")), 4),
                    "mono": mono,
                    "gated_net": round(edge.get("model_gated", {}).get("net_mean") or 0.0, 1),
                    "takeall_net": round(edge.get("take_all", {}).get("net_mean") or 0.0, 1),
                    "verdict": "EDGE" if rep.get("verdict", "").startswith("EDGE") else "no",
                })

    ok = [r for r in rows if r.get("cv_auc") is not None]
    ok.sort(key=lambda r: (r["cv_auc"] or 0), reverse=True)
    print(f"\n{'tf':4s} {'set':22s} {'primary':9s} {'n':>5s} {'cv_auc':>7s} {'mono':>5s} "
          f"{'gated':>8s} {'takeall':>8s}  verdict")
    for r in ok:
        print(f"{r['tf']:4s} {r['set']:22s} {r['primary']:9s} {str(r['n']):>5s} "
              f"{r['cv_auc']:7.4f} {str(r['mono']):>5s} {r['gated_net']:8.1f} {r['takeall_net']:8.1f}  {r['verdict']}")
    skipped = [r for r in rows if r.get("cv_auc") is None]
    if skipped:
        names = ", ".join(f"{r['tf']}/{r['set']}/{r['primary']}" for r in skipped)
        print(f"\nskipped (too few events / error): {names}")
    best = ok[0] if ok else None
    real = [r for r in ok if r["verdict"] == "EDGE" and r["mono"] and r["gated_net"] > r["takeall_net"]]
    print(f"\nbest CV AUC: {best['cv_auc'] if best else 'n/a'} "
          f"({best['tf']}/{best['set']}/{best['primary']})" if best else "no results")
    print(f"combos passing the FULL edge bar (AUC>0.5 + monotonic + gated>takeall + EDGE verdict): {len(real)}")
    for r in real:
        print(f"   -> {r['tf']}/{r['set']}/{r['primary']}  AUC={r['cv_auc']} gated={r['gated_net']}")
    if not real:
        print("   -> NONE. The honest NO-EDGE verdict stands; no SL tweak changes this.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
