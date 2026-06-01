"""The honest research loop: rounds of bounded search, hard gating, one lockbox shot.

NOT infinite. It is finite by construction — a bounded grid per round, a bounded number
of rounds, and a hard cumulative trial cap. It stops on one of:
  * SUCCESS  — a candidate passes every in-research gate AND is confirmed on the lockbox;
  * NO EDGE  — the hypothesis space is exhausted, or the trial cap is hit, or in-research
               winners keep failing the lockbox (the in-research/OOS gap is itself the
               honest finding).

The most likely outcome on low timeframes is NO EDGE: per-trade edge must clear
spread+slippage twice, and at AUC~0.52 the gross signal is too thin. The loop is built
to report that truthfully rather than search until noise crosses a line.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

from backend.data.parquet_store import ParquetStore
from backend.research.gate import AcceptGate, GateResult, evaluate_candidate
from backend.research.lockbox import Lockbox
from backend.research.spaces import ResearchSpec, available_rounds, round_specs
from backend.research.trials import TrialLog
from backend.research.walk_forward import holdout_eval
from backend.utils.config import effective_costs, load_config

_TF_MINUTES = {"1m": 1, "5m": 5, "15m": 15, "30m": 30, "1h": 60, "4h": 240, "1d": 1440}


@dataclass
class LoopReport:
    status: str                          # "EDGE_CONFIRMED" | "NO_EDGE"
    n_trials: int
    rounds_run: int
    best: dict | None = None             # promoted candidate + holdout confirmation
    lockbox_rejections: list[dict] = field(default_factory=list)
    closest: list[dict] = field(default_factory=list)  # nearest-miss configs for honesty

    def render(self) -> str:
        lines = [f"=== RESEARCH LOOP REPORT: {self.status} ===",
                 f"trials evaluated (cumulative): {self.n_trials}",
                 f"rounds run: {self.rounds_run}"]
        if self.status == "EDGE_CONFIRMED" and self.best:
            b = self.best
            lines += ["", "ROBUST EDGE FOUND AND CONFIRMED ON LOCKBOX:",
                      f"  config:        {b['label']}",
                      f"  research DSR:  {b['dsr']:.3f}  (deflated over {b['n_trials']} trials)",
                      f"  research net/trade: {b['research_net_mean']:.1f}",
                      f"  HOLDOUT net/trade:  {b['holdout']['net_mean']:.1f}  "
                      f"(n={b['holdout']['n_trades']}, win_rate={b['holdout']['win_rate']:.3f}, "
                      f"ece={b['holdout']['oos_ece']:.3f})"]
        else:
            lines += ["", "NO EDGE FOUND.",
                      "  No configuration cleared the in-research gates AND the lockbox.",
                      "  This is a valid, honest result — not a failure. On low timeframes,",
                      "  costs (spread+slippage charged on both fills) most often eat the edge."]
            if self.lockbox_rejections:
                lines.append(f"  in-research winners rejected by the holdout: {len(self.lockbox_rejections)} "
                             f"(direct evidence of overfitting — the gap is the finding)")
            if self.closest:
                lines.append("  closest in-research misses:")
                for c in self.closest[:5]:
                    lines.append(f"    - {c['label']}: stopped at [{c['reason']}]")
        return "\n".join(lines)


def _embargo(timeframes: list[str], max_hold_bars: int) -> pd.Timedelta:
    coarsest = max(_TF_MINUTES.get(tf, 240) for tf in timeframes)
    return pd.Timedelta(minutes=coarsest * max_hold_bars)


def _make_confirm_runner(spec: ResearchSpec, research_bars: pd.DataFrame, symbol_spec,
                         costs_cfg, atr_lookback: int):
    def runner(lockbox_bars):
        holdout = lockbox_bars(spec.timeframe)
        return holdout_eval(
            research_bars, holdout, symbol_spec, costs_cfg, timeframe=spec.timeframe,
            primary=spec.primary, feature_subset=spec.features(), barrier_cfg=spec.barrier_cfg(),
            threshold_quantile=spec.threshold_quantile, model=spec.model,
            calib_method=spec.calib_method, atr_lookback=atr_lookback,
            event_kwargs=spec.primary_kwargs(), event_filter=spec.event_filter(),
            barrier_mode=spec.barrier_mode, rr=spec.rr, breakeven_r=spec.breakeven_r,
        )
    return runner


def run_research_loop(
    *,
    max_rounds: int = 1,
    rounds: list[int] | None = None,
    max_trials: int = 4000,
    holdout_months: int = 18,
    root: str = "storage/research",
    config_dir: str = "config",
    log=print,
) -> LoopReport:
    cfg, syms = load_config(config_dir)
    spec_sym = syms.get()
    costs = effective_costs(cfg, spec_sym)
    store = ParquetStore(cfg.storage.root)
    atr_lookback = cfg.labeling.vol.lookback

    lockbox = Lockbox.load_or_create(
        store, spec_sym.name, timeframes=cfg.timeframes, holdout_months=holdout_months,
        embargo=_embargo(cfg.timeframes, cfg.labeling.barriers.max_hold_bars), root=root,
    )
    trial_log = TrialLog.load(root)
    gate = AcceptGate()
    log(f"lockbox split={lockbox.split_ts.date()} embargo={lockbox.embargo} "
        f"| starting trials={trial_log.n_trials}")

    rounds = rounds if rounds is not None else [r for r in available_rounds() if r <= max_rounds]
    lockbox_rejections: list[dict] = []
    closest: list[GateResult] = []
    rounds_run = 0

    for round_idx in rounds:
        rounds_run += 1
        specs = round_specs(round_idx)
        total_specs = max(1, len(specs))
        log(f"\n--- round {round_idx}: {len(specs)} configs ---")
        candidates: list[GateResult] = []
        for i, spec in enumerate(specs, start=1):
            if trial_log.n_trials >= max_trials:
                log(f"trial cap {max_trials} reached — stopping search")
                break
            if trial_log.has_hash(spec.hash()):
                pct = int(round(100.0 * i / total_specs))
                log(f"  progress~{pct:3d}%  skipped cached {spec.label()}")
                continue  # already evaluated in a prior run (counts already)
            tf_gate = gate.for_timeframe(spec.timeframe)  # extra cost scrutiny on low TFs
            res = evaluate_candidate(spec, lockbox, tf_gate, trial_log, spec_sym, costs,
                                     round_idx=round_idx, atr_lookback=atr_lookback)
            tag = "PROMOTE" if res.promoted else f"reject[{res.stage}]"
            pct = int(round(100.0 * i / total_specs))
            log(f"  progress~{pct:3d}%  {tag:14s} {res.label}  -> {res.reason}")
            if res.promoted:
                candidates.append(res)
            elif res.stage == "B":
                closest.append(res)

        if candidates:
            best = max(candidates, key=lambda r: (r.dsr["dsr"], r.wf.pooled_net_mean))
            log(f"\nbest in-research candidate: {best.label} (DSR {best.dsr['dsr']:.3f}) "
                f"-> ONE lockbox confirmation")
            research_bars = lockbox.research_bars(best.spec.timeframe)
            runner = _make_confirm_runner(best.spec, research_bars, spec_sym, costs, atr_lookback)
            confirm = lockbox.confirm(best.spec.hash(), runner)
            log(f"  holdout: net/trade={confirm['net_mean']:.1f} n={confirm['n_trades']} "
                f"win_rate={confirm.get('win_rate', float('nan')):.3f} ece={confirm['oos_ece']:.3f}")
            best_gate = gate.for_timeframe(best.spec.timeframe)
            if confirm["net_positive"] and confirm["calibration_ok"] and confirm["n_trades"] >= best_gate.min_trades:
                return LoopReport(
                    status="EDGE_CONFIRMED", n_trials=trial_log.n_trials, rounds_run=rounds_run,
                    best={"label": best.label, "dsr": best.dsr["dsr"], "n_trials": best.dsr["n_trials"],
                          "research_net_mean": best.wf.pooled_net_mean, "holdout": confirm},
                )
            trial_log.note_lockbox_rejection(best.spec.hash(), confirm)
            lockbox_rejections.append({"label": best.label, "confirm": confirm})
            log("  -> lockbox REJECTED the in-research winner; continuing search")

        if trial_log.n_trials >= max_trials:
            break

    closest_sorted = sorted(
        ({"label": c.label, "reason": c.reason,
          "net_mean": (c.wf.pooled_net_mean if c.wf else None)} for c in closest),
        key=lambda d: -(d["net_mean"] or -1e9),
    )
    return LoopReport(
        status="NO_EDGE", n_trials=trial_log.n_trials, rounds_run=rounds_run,
        lockbox_rejections=lockbox_rejections, closest=closest_sorted,
    )
