"""The deploy gate for AI-sized SL/TP (adaptive levels) — Phase 4.

The MFE/MAE excursion regressors (trained in [scripts/train_levels.py](scripts/train_levels.py),
OOS-tested in [scripts/validate_levels.py](scripts/validate_levels.py)) may *look* like an
edge on a single holdout and still be a regime fluke — we measured exactly that: 5m adaptive
levels showed +48 net on one holdout but beat fixed-ATR in only 2 of 4 walk-forward folds.

So a single OOS win is NOT sufficient to deploy. This module is the one place that decides
whether adaptive levels are robust enough to replace fixed-ATR levels in the decision engine,
and the one guard a deploy path must call. The rule, kept as a pure function so it is
unit-testable without any data:

    adaptive levels are ROBUST  iff
      * there are at least MIN_FOLDS walk-forward folds, AND
      * AI beat fixed AND was net-positive in >= MIN_FRAC_FOLDS of them, AND
      * AI also beat fixed AND was net-positive on the final unseen holdout.

If not robust, :func:`assert_levels_robust` raises and the caller must fall back to fixed-ATR
levels. "We couldn't prove it generalizes" -> ship the honest, simpler exit.
"""

from __future__ import annotations

from dataclasses import dataclass

MIN_FOLDS = 3
MIN_FRAC_FOLDS = 2.0 / 3.0   # not one or two lucky folds


class AdaptiveLevelsNotRobust(RuntimeError):
    """Raised when adaptive SL/TP fail the walk-forward consistency gate."""


@dataclass(frozen=True)
class LevelsWFVerdict:
    folds: int
    wins: int                  # folds where AI net > fixed net AND AI net > 0
    holdout_ai_net: float
    holdout_fixed_net: float

    @property
    def frac(self) -> float:
        return self.wins / self.folds if self.folds else 0.0

    @property
    def holdout_better(self) -> bool:
        return self.holdout_ai_net > self.holdout_fixed_net and self.holdout_ai_net > 0

    @property
    def robust(self) -> bool:
        return (self.folds >= MIN_FOLDS
                and self.frac >= MIN_FRAC_FOLDS
                and self.holdout_better)

    def reason(self) -> str:
        if self.folds < MIN_FOLDS:
            return f"only {self.folds} usable folds (need >= {MIN_FOLDS})"
        if self.frac < MIN_FRAC_FOLDS:
            return (f"AI beat fixed AND net>0 in only {self.wins}/{self.folds} folds "
                    f"(need >= {MIN_FRAC_FOLDS:.2f})")
        if not self.holdout_better:
            return (f"holdout AI net {self.holdout_ai_net:.1f} did not beat fixed "
                    f"{self.holdout_fixed_net:.1f} (and be positive)")
        return "robust across folds + holdout"


def levels_wf_verdict(fold_ai_nets, fold_fixed_nets, holdout_ai_net, holdout_fixed_net) -> LevelsWFVerdict:
    """Build the verdict from per-fold net/trade of AI vs fixed, plus the holdout pair."""
    folds = min(len(fold_ai_nets), len(fold_fixed_nets))
    wins = sum(1 for a, f in zip(fold_ai_nets, fold_fixed_nets) if a > f and a > 0)
    return LevelsWFVerdict(folds=folds, wins=wins,
                           holdout_ai_net=float(holdout_ai_net),
                           holdout_fixed_net=float(holdout_fixed_net))


def assert_levels_robust(verdict: LevelsWFVerdict) -> None:
    """Gate any deploy of adaptive levels. Raises unless the verdict is robust.

    Call this immediately before swapping adaptive SL/TP in for fixed-ATR levels in the
    decision engine. On failure the caller MUST keep fixed-ATR levels."""
    if not verdict.robust:
        raise AdaptiveLevelsNotRobust(
            "adaptive SL/TP not robust enough to deploy: " + verdict.reason()
            + " — falling back to fixed-ATR levels.")
