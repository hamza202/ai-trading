"""Overfitting diagnostics required by the constitution: Probabilistic / Deflated
Sharpe Ratio and the Probability of Backtest Overfitting (PBO) via CSCV.

References: Bailey & López de Prado, "The Deflated Sharpe Ratio" (2014) and "The
Probability of Backtest Overfitting" (2015). These adjust a backtest's apparent
performance for (a) the number of strategy configurations tried and (b) the
non-normality of returns — the two ways a backtest most often fools its author.

All functions are pure (no future leakage concern — they consume realized returns).
"""

from __future__ import annotations

import math
from itertools import combinations

import numpy as np
from scipy.stats import norm

_EULER = 0.5772156649015329


def sharpe(returns: np.ndarray) -> float:
    """Per-observation (non-annualized) Sharpe of a return series."""
    r = np.asarray(returns, float)
    r = r[np.isfinite(r)]
    if len(r) < 2:
        return 0.0
    sd = r.std(ddof=1)
    return float(r.mean() / sd) if sd > 0 else 0.0


def probabilistic_sharpe_ratio(
    sr: float, n: int, skew: float = 0.0, kurt: float = 3.0, sr_star: float = 0.0
) -> float:
    """P(true SR > sr_star) given observed per-obs ``sr`` over ``n`` samples.

    ``kurt`` is the non-excess kurtosis (normal = 3). Returns a probability in [0,1].
    """
    if n < 2:
        return float("nan")
    denom = 1.0 - skew * sr + (kurt - 1.0) / 4.0 * sr * sr
    if denom <= 0:
        return float("nan")
    z = (sr - sr_star) * math.sqrt(n - 1) / math.sqrt(denom)
    return float(norm.cdf(z))


def expected_max_sharpe(var_sr: float, n_trials: int) -> float:
    """Expected maximum of ``n_trials`` independent Sharpe estimates with variance
    ``var_sr`` (the null benchmark a single backtest must beat)."""
    if n_trials < 2 or var_sr <= 0:
        return 0.0
    e = math.e
    z1 = norm.ppf(1.0 - 1.0 / n_trials)
    z2 = norm.ppf(1.0 - 1.0 / (n_trials * e))
    return float(math.sqrt(var_sr) * ((1.0 - _EULER) * z1 + _EULER * z2))


def deflated_sharpe_ratio(
    sharpes: np.ndarray, n_obs: int, skew: float = 0.0, kurt: float = 3.0
) -> dict:
    """Deflate the BEST Sharpe among ``sharpes`` (one per tried config) for multiple
    testing. Returns the DSR probability and the benchmark it was tested against.

    DSR = PSR(best_sr, sr_star = expected_max_sharpe(var(sharpes), n_trials)). A DSR
    well below ~0.95 means the best configuration is not significant after accounting
    for how many were tried.
    """
    s = np.asarray(sharpes, float)
    s = s[np.isfinite(s)]
    n_trials = len(s)
    if n_trials == 0:
        return {"dsr": float("nan"), "sr_best": float("nan"), "sr_star": float("nan"), "n_trials": 0}
    sr_best = float(s.max())
    var_sr = float(s.var(ddof=1)) if n_trials > 1 else 0.0
    sr_star = expected_max_sharpe(var_sr, n_trials)
    dsr = probabilistic_sharpe_ratio(sr_best, n_obs, skew, kurt, sr_star)
    return {"dsr": dsr, "sr_best": sr_best, "sr_star": sr_star, "n_trials": n_trials}


def pbo_cscv(returns_matrix: np.ndarray, n_splits: int = 16) -> dict:
    """Probability of Backtest Overfitting via Combinatorially-Symmetric CV.

    ``returns_matrix`` is shape (T observations, N configurations) of per-period
    returns. The rows are partitioned into ``n_splits`` contiguous chunks; for every
    way of choosing half the chunks as in-sample (IS) and the rest as out-of-sample
    (OOS), we pick the IS-best config (max Sharpe) and record its OOS performance rank.
    PBO = P(the IS-best config lands in the worse OOS half) = P(logit rank < 0).

    A PBO near 0 means the selection generalizes; near 0.5+ means backtest overfitting
    (the apparent best is no better than a coin flip out of sample).
    """
    M = np.asarray(returns_matrix, float)
    T, N = M.shape
    if N < 2 or T < n_splits or n_splits % 2 != 0:
        return {"pbo": float("nan"), "n_combos": 0, "n_configs": int(N)}

    chunks = np.array_split(np.arange(T), n_splits)
    half = n_splits // 2
    logits: list[float] = []
    for is_idx in combinations(range(n_splits), half):
        is_rows = np.concatenate([chunks[i] for i in is_idx])
        oos_rows = np.concatenate([chunks[i] for i in range(n_splits) if i not in is_idx])
        is_sr = np.array([sharpe(M[is_rows, j]) for j in range(N)])
        oos_sr = np.array([sharpe(M[oos_rows, j]) for j in range(N)])
        best = int(np.argmax(is_sr))
        # Relative rank of the IS-best config among OOS Sharpes (1 = best OOS).
        rank = (oos_sr <= oos_sr[best]).sum() / N
        rank = min(max(rank, 1.0 / (N + 1)), 1.0 - 1.0 / (N + 1))  # avoid +-inf logit
        logits.append(math.log(rank / (1.0 - rank)))
    if not logits:
        return {"pbo": float("nan"), "n_combos": 0, "n_configs": int(N)}
    pbo = float(np.mean(np.array(logits) <= 0.0))
    return {"pbo": pbo, "n_combos": len(logits), "n_configs": int(N), "logit_mean": float(np.mean(logits))}
