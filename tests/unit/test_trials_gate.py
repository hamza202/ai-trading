"""TrialLog must count every trial across restarts (so DSR deflation is honest) and
expose the Sharpe population + a returns matrix for PBO. The gate's quartile-monotonic
helper and threshold defaults are also pinned here."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from backend.research.gate import AcceptGate, _quartile_monotonic
from backend.research.trials import TrialLog


def _wf(series, net_mean=10.0):
    return SimpleNamespace(gated_net_series=list(series), pooled_net_mean=net_mean,
                           n_gated=len(series))


def test_trial_log_counts_persist_across_reload(tmp_path):
    tl = TrialLog(tmp_path / "trials.jsonl")
    tl.record_screened("h1", "a", 1, "cv_auc")
    tl.record_screened("h2", "b", 1, "n_events")
    rng = np.random.default_rng(0)
    tl.record_walkforward("h3", "c", 1, _wf(rng.normal(5, 50, size=40)), promoted=True)
    assert tl.n_trials == 3
    assert tl.has_hash("h2") and not tl.has_hash("nope")

    reloaded = TrialLog(tmp_path / "trials.jsonl")  # restart cannot reset the count
    assert reloaded.n_trials == 3
    assert len(reloaded.all_sharpes()) == 3
    # screened trials contribute Sharpe 0; the walk-forward trial contributes its own
    assert (reloaded.all_sharpes()[:2] == 0.0).all()


def test_returns_matrix_needs_two_qualifying_configs(tmp_path):
    tl = TrialLog(tmp_path / "trials.jsonl")
    rng = np.random.default_rng(1)
    # one config with enough trades -> not enough for PBO (need >=2)
    tl.record_walkforward("h1", "a", 1, _wf(rng.normal(0, 1, size=40)), promoted=False)
    assert tl.returns_matrix_top_configs(n_buckets=20).shape[1] == 0
    tl.record_walkforward("h2", "b", 1, _wf(rng.normal(0, 1, size=40)), promoted=False)
    M = tl.returns_matrix_top_configs(n_buckets=20)
    assert M.shape == (20, 2)


def test_quartile_monotonic_helper():
    good = [{"quartile": 1, "net_mean": -5.0, "win_rate": 0.3},
            {"quartile": 4, "net_mean": 10.0, "win_rate": 0.6}]
    bad = [{"quartile": 1, "net_mean": 10.0, "win_rate": 0.6},
           {"quartile": 4, "net_mean": -5.0, "win_rate": 0.3}]
    assert _quartile_monotonic(good)
    assert not _quartile_monotonic(bad)
    assert not _quartile_monotonic([])


def test_accept_gate_defaults_are_strict():
    g = AcceptGate()
    assert g.min_cv_auc >= 0.53 and g.min_dsr >= 0.95 and g.max_pbo <= 0.20
    assert g.min_frac_folds_positive >= 0.66 and g.min_trades >= 50


def test_for_timeframe_hardens_low_tf_and_leaves_high_tf():
    g = AcceptGate()
    # low TFs get a strictly larger cost cushion and trade/event floor (extra cost scrutiny)
    for tf in ("1m", "5m", "15m"):
        h = g.for_timeframe(tf)
        assert h.cost_cushion > g.cost_cushion
        assert h.min_trades > g.min_trades
        assert h.min_events > g.min_events
        assert h.min_cv_auc >= g.min_cv_auc
    # 1m is the strictest of the three
    assert g.for_timeframe("1m").cost_cushion >= g.for_timeframe("5m").cost_cushion
    assert g.for_timeframe("5m").cost_cushion >= g.for_timeframe("15m").cost_cushion
    # high TFs are unchanged — that is where a real edge is easiest to establish first
    assert g.for_timeframe("4h") == g
    assert g.for_timeframe("1h") == g


def test_for_timeframe_never_loosens_a_raised_base():
    # if the base is already stricter than an override, the override must not relax it
    g = AcceptGate(cost_cushion=0.9, min_trades=500)
    h = g.for_timeframe("1m")
    assert h.cost_cushion == 0.9 and h.min_trades == 500
