"""Tests for the overfitting diagnostics: PSR/DSR monotonicity and PBO behaviour on
a dominant strategy (low PBO) vs pure noise (PBO ~ 0.5)."""
import numpy as np

from backend.validation.overfitting import (
    deflated_sharpe_ratio,
    pbo_cscv,
    probabilistic_sharpe_ratio,
    sharpe,
)


def test_psr_increases_with_samples():
    # Same observed SR is more credible with more observations.
    p_small = probabilistic_sharpe_ratio(sr=0.1, n=30)
    p_large = probabilistic_sharpe_ratio(sr=0.1, n=3000)
    assert 0.0 <= p_small <= 1.0 and 0.0 <= p_large <= 1.0
    assert p_large > p_small


def test_dsr_penalizes_many_trials():
    rng = np.random.default_rng(0)
    # 50 trial Sharpes around 0; the max is large by luck -> DSR should be modest.
    sharpes = rng.normal(0.0, 0.05, size=50)
    out = deflated_sharpe_ratio(sharpes, n_obs=500)
    assert out["n_trials"] == 50
    assert out["sr_star"] > 0  # benchmark lifted by multiple testing
    assert 0.0 <= out["dsr"] <= 1.0


def test_pbo_low_for_dominant_strategy():
    rng = np.random.default_rng(1)
    T, N = 800, 10
    M = rng.normal(0.0, 1.0, size=(T, N))
    M[:, 0] += 0.5  # config 0 strictly better everywhere
    out = pbo_cscv(M, n_splits=10)
    assert out["pbo"] < 0.2  # the genuinely-best config generalizes OOS


def test_pbo_high_for_pure_noise():
    rng = np.random.default_rng(2)
    M = rng.normal(0.0, 1.0, size=(800, 10))  # no real best
    out = pbo_cscv(M, n_splits=10)
    assert 0.3 <= out["pbo"] <= 0.7  # selecting the IS-best is ~a coin flip OOS


def test_sharpe_zero_on_constant():
    assert sharpe(np.ones(50)) == 0.0
