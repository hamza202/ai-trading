"""The hard, multi-criteria accept gate.

Two stages. Stage A is a cheap discrimination screen (one ``train_meta_model`` call)
that kills most configs. Stage B is the expensive walk-forward plus the overfitting
deflation (DSR/PBO). A candidate is PROMOTED — i.e. earns the single allowed lockbox
confirmation — only if it passes EVERY criterion. Every config evaluated, including the
ones killed in Stage A, is recorded in the TrialLog so the DSR benchmark reflects the
true breadth of the search.

All thresholds live in :class:`AcceptGate` so the bar is explicit and tunable in one
place — never scattered as magic numbers through the loop.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from backend.models.train import train_meta_model
from backend.research.spaces import ResearchSpec
from backend.research.trials import TrialLog
from backend.research.walk_forward import WalkForwardResult, walk_forward
from backend.validation.overfitting import deflated_sharpe_ratio, pbo_cscv


# Per-timeframe gate hardening. CLAUDE.md mandates EXTRA cost scrutiny on low timeframes:
# spread+slippage are charged on both fills, so a small gross move on 1m/5m is eaten alive.
# We therefore demand a larger edge-over-cost cushion AND more trades/events the lower the
# timeframe, so a thin low-TF "edge" cannot squeak past on a small, lucky sample. Timeframes
# not listed (1h/4h/1d) keep the base thresholds — that is where a real edge is easiest first.
_TF_OVERRIDES: dict[str, dict] = {
    "1m":  {"cost_cushion": 0.50, "min_trades": 120, "min_events": 1500, "min_cv_auc": 0.54},
    "5m":  {"cost_cushion": 0.40, "min_trades": 90,  "min_events": 1200, "min_cv_auc": 0.535},
    "15m": {"cost_cushion": 0.30, "min_trades": 70,  "min_events": 1000},
}


@dataclass
class AcceptGate:
    # Stage A (cheap discrimination screen)
    min_cv_auc: float = 0.53          # beat the ~0.52 noise floor with margin
    min_events: int = 800             # enough for stable walk-forward + trade counts
    max_ece: float = 0.05             # displayed confidence must stay honest
    # Stage B (walk-forward + overfitting)
    cost_cushion: float = 0.25        # net/trade must be >= this * mean round-trip cost
    min_frac_folds_positive: float = 0.66  # not one lucky fold
    min_trades: int = 50              # statistical floor (display "last 20" is not a gate)
    min_dsr: float = 0.95             # Bailey & Lopez de Prado significance bar
    max_pbo: float = 0.20             # selected-best must generalize out of sample

    def for_timeframe(self, timeframe: str) -> "AcceptGate":
        """Return a copy with low-timeframe overrides applied (stricter on 1m/5m/15m).

        Base thresholds are preserved for any timeframe not in ``_TF_OVERRIDES``; an
        override never *loosens* the gate (we take the stricter of base vs override) so
        a future base-threshold bump cannot be silently undone by a stale override."""
        ov = _TF_OVERRIDES.get(timeframe)
        if not ov:
            return self
        # max_pbo/max_ece are upper bounds (lower = stricter); the rest are lower bounds.
        stricter = {}
        for k, v in ov.items():
            cur = getattr(self, k)
            stricter[k] = min(cur, v) if k in ("max_pbo", "max_ece") else max(cur, v)
        return replace(self, **stricter)


@dataclass
class GateResult:
    spec: ResearchSpec
    promoted: bool
    reason: str
    stage: str                         # "A" | "B" | "promote"
    wf: WalkForwardResult | None = None
    dsr: dict | None = None
    pbo: dict | None = None

    @property
    def label(self) -> str:
        return self.spec.label()


def _quartile_monotonic(by_quartile: list[dict]) -> bool:
    if not by_quartile:
        return False
    top = next((q for q in by_quartile if q.get("quartile") == 4), None)
    bot = next((q for q in by_quartile if q.get("quartile") == 1), None)
    if not top or not bot:
        return False
    tn, bn = top.get("net_mean"), bot.get("net_mean")
    if tn is None or bn is None:
        return False
    return bool(tn > bn and top.get("win_rate", 0) > bot.get("win_rate", 0))


def evaluate_candidate(
    spec: ResearchSpec,
    lockbox,
    gate: AcceptGate,
    trial_log: TrialLog,
    symbol_spec,
    costs_cfg,
    *,
    round_idx: int = 1,
    atr_lookback: int = 14,
) -> GateResult:
    sh = spec.hash()
    label = spec.label()
    efilter = spec.event_filter()
    bars = lockbox.research_bars(spec.timeframe)  # NEVER the holdout slice

    # --- Stage A: cheap discrimination screen ----------------------------- #
    _, rep = train_meta_model(
        bars, symbol_spec, costs_cfg, primary_kind=spec.primary, model=spec.model,
        barrier_cfg=spec.barrier_cfg(), atr_lookback=atr_lookback,
        timeframe=spec.timeframe, feature_subset=spec.features(), event_filter=efilter,
        barrier_mode=spec.barrier_mode, rr=spec.rr, primary_kwargs=spec.primary_kwargs(),
    )
    if rep.get("error"):
        trial_log.record_screened(sh, label, round_idx, "too few events")
        return GateResult(spec, False, "too few events", "A")
    cv_auc = (rep.get("purged_cv") or {}).get("auc")
    if cv_auc is None or cv_auc < gate.min_cv_auc:
        trial_log.record_screened(sh, label, round_idx, f"cv_auc={cv_auc}")
        return GateResult(spec, False, f"cv_auc {cv_auc} < {gate.min_cv_auc}", "A")
    if rep["n_events"] < gate.min_events:
        trial_log.record_screened(sh, label, round_idx, f"n_events={rep['n_events']}")
        return GateResult(spec, False, f"n_events {rep['n_events']} < {gate.min_events}", "A")
    ece = (rep.get("test_calibrated") or {}).get("ece", float("nan"))
    if not np.isfinite(ece) or ece > gate.max_ece:
        trial_log.record_screened(sh, label, round_idx, f"ece={ece}")
        return GateResult(spec, False, f"ece {ece} > {gate.max_ece}", "A")
    if not _quartile_monotonic((rep.get("edge") or {}).get("by_quartile", [])):
        trial_log.record_screened(sh, label, round_idx, "quartiles not monotonic")
        return GateResult(spec, False, "confidence quartiles not monotonic", "A")

    # --- Stage B: walk-forward + overfitting deflation -------------------- #
    wf = walk_forward(
        bars, symbol_spec, costs_cfg, timeframe=spec.timeframe, primary=spec.primary,
        feature_subset=spec.features(), barrier_cfg=spec.barrier_cfg(),
        threshold_quantile=spec.threshold_quantile, model=spec.model,
        calib_method=spec.calib_method, atr_lookback=atr_lookback,
        event_kwargs=spec.primary_kwargs(), event_filter=efilter,
        barrier_mode=spec.barrier_mode, rr=spec.rr, breakeven_r=spec.breakeven_r,
        hash_override=sh,
    )

    def _reject_B(reason: str) -> GateResult:
        trial_log.record_walkforward(sh, label, round_idx, wf, promoted=False, reason=reason)
        return GateResult(spec, False, reason, "B", wf=wf)

    if not wf.has_trades or wf.n_folds_used == 0:
        return _reject_B("no gated OOS trades")
    if wf.pooled_net_mean <= 0:
        return _reject_B(f"net/trade {wf.pooled_net_mean:.1f} <= 0 OOS")
    if wf.pooled_net_mean < gate.cost_cushion * wf.cost_mean:
        return _reject_B(f"edge {wf.pooled_net_mean:.1f} < {gate.cost_cushion}x cost {wf.cost_mean:.1f}")
    if wf.frac_folds_positive < gate.min_frac_folds_positive:
        return _reject_B(f"only {wf.frac_folds_positive:.2f} folds net-positive (fold-fragile)")
    if wf.n_gated < gate.min_trades:
        return _reject_B(f"n_gated {wf.n_gated} < {gate.min_trades}")
    if not wf.quartile_monotonic:
        return _reject_B("OOS confidence quartiles not informative")
    if not np.isfinite(wf.oos_ece) or wf.oos_ece > gate.max_ece:
        return _reject_B(f"OOS ece {wf.oos_ece} > {gate.max_ece}")

    # Record the trial FIRST so DSR/PBO include this candidate in the population.
    trial_log.record_walkforward(sh, label, round_idx, wf, promoted=False)
    dsr = deflated_sharpe_ratio(trial_log.all_sharpes(), n_obs=wf.n_gated)
    if not np.isfinite(dsr["dsr"]) or dsr["dsr"] < gate.min_dsr:
        return GateResult(spec, False, f"DSR {dsr['dsr']:.3f} < {gate.min_dsr} "
                          f"(deflated over {dsr['n_trials']} trials)", "B", wf=wf, dsr=dsr)
    M = trial_log.returns_matrix_top_configs()
    pbo = pbo_cscv(M, n_splits=10) if M.shape[1] >= 2 else {"pbo": float("nan"), "n_configs": int(M.shape[1])}
    # PBO is only meaningful with >=2 competing configs; with fewer, there is no
    # selection to overfit, so an inconclusive PBO does not block (DSR still guards).
    if np.isfinite(pbo["pbo"]) and pbo["pbo"] > gate.max_pbo:
        return GateResult(spec, False, f"PBO {pbo['pbo']:.2f} > {gate.max_pbo}", "B", wf=wf, dsr=dsr, pbo=pbo)

    return GateResult(spec, True, "passed all in-research gates", "promote", wf=wf, dsr=dsr, pbo=pbo)
