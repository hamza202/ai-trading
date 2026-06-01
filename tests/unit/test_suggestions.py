"""The suggestion engine must turn each diagnosed failure mode into the RIGHT bounded next
step (Phase 5): costs -> bigger target + harder gate, timeouts -> closer target, tight stop
-> wider stop, no-edge -> DROP (never an exit tweak), concentration -> a causal filter. Each
proposed spec must stay inside the bounded caps so the trial budget remains trackable."""

from __future__ import annotations

from backend.research.spaces import ResearchSpec
from backend.research.suggestions import (
    BELOW_BREAKEVEN, COSTS_DOMINATE, NO_GROSS_EDGE, SESSION_CONCENTRATED,
    STOPS_TOO_TIGHT, TARGETS_TOO_FAR, suggest, suggested_specs,
)


def _spec(tf="5m", barrier_mode="structure", **kw):
    base = dict(timeframe=tf, primary="confluence", feature_set_name="lean",
                tp=2.0, sl=1.0, max_hold=24, threshold_quantile=0.85,
                barrier_mode=barrier_mode, rr=2.0)
    base.update(kw)
    return ResearchSpec(**base)


def _rep(diagnosis, *, n=500, avg_net=-5.0, outcomes=None, by_session=None, by_regime=None):
    return {"n_trades": n, "win_rate": 0.5, "avg_net": avg_net, "avg_gross": 10.0,
            "breakeven_win_rate": 0.6, "edge_over_breakeven": -0.1, "cost_to_gross": 0.8,
            "outcomes": outcomes or {"tp": 200, "sl": 250, "timeout": 50},
            "diagnosis": diagnosis, "by_session": by_session or {}, "by_regime": by_regime or {}}


def test_no_gross_edge_drops_and_proposes_no_spec():
    s = suggest(_rep(["NO GROSS EDGE: entries have non-positive expectancy ..."]), _spec())
    assert len(s) == 1
    assert s[0].failure == NO_GROSS_EDGE and s[0].decision == "drop" and s[0].spec is None


def test_error_report_drops():
    s = suggest({"error": "no resolvable trades"}, _spec())
    assert s[0].decision == "drop" and s[0].spec is None


def test_costs_dominate_raises_target_hardens_gate_and_offers_coarser_tf():
    s = suggest(_rep(["COSTS DOMINATE: average move is small ..."]), _spec(tf="5m", rr=2.0))
    primary = s[0]
    assert primary.failure == COSTS_DOMINATE and primary.decision == "test"
    # structure mode -> rr stepped up by exactly 1.0, gate hardened by exactly 0.05
    assert primary.spec.rr == 3.0
    assert primary.spec.threshold_quantile == 0.9
    # second suggestion bumps 5m -> 15m (execution -> bias)
    assert any(x.spec is not None and x.spec.timeframe == "15m" for x in s)


def test_costs_dominate_atr_mode_raises_tp_not_rr():
    s = suggest(_rep(["COSTS DOMINATE: ..."]), _spec(barrier_mode="atr", tp=2.0))
    assert s[0].spec.tp == 3.0  # 2.0 * 1.5, capped at 4.0


def test_targets_too_far_when_timeout_dominated():
    rep = _rep(["No single dominant failure mode; edge (if any) is marginal vs noise."],
               outcomes={"tp": 50, "sl": 100, "timeout": 350})  # 70% timeouts
    s = suggest(rep, _spec(rr=3.0))
    assert any(x.failure == TARGETS_TOO_FAR and x.spec.rr == 2.5 for x in s)


def test_stops_too_tight_widens_atr_stop_but_needs_code_for_structure():
    diag = ["STOPS TOO TIGHT: >40% of losers were +1R in profit ..."]
    atr = suggest(_rep(diag), _spec(barrier_mode="atr", sl=1.0))
    assert atr[0].failure == STOPS_TOO_TIGHT and atr[0].spec.sl == 1.5
    struct = suggest(_rep(diag), _spec(barrier_mode="structure"))
    assert struct[0].decision == "needs_code" and struct[0].spec is None


def test_below_breakeven_hardens_gate():
    s = suggest(_rep(["BELOW BREAKEVEN: win rate 0.50 < required 0.60 ..."]), _spec(threshold_quantile=0.85))
    assert s[0].failure == BELOW_BREAKEVEN and s[0].spec.threshold_quantile == 0.9


def test_session_concentration_adds_supported_gate():
    rep = _rep(["No single dominant failure mode; edge (if any) is marginal vs noise."],
               avg_net=-2.0,
               by_session={"london": {"n": 120, "win_rate": 0.6, "gross_mean": 30.0, "net_mean": 12.0},
                           "asia": {"n": 200, "win_rate": 0.4, "gross_mean": -5.0, "net_mean": -10.0}})
    s = suggest(rep, _spec(session_gate=None))
    sess = [x for x in s if x.failure == SESSION_CONCENTRATED]
    assert sess and sess[0].spec.session_gate == "london_overlap"


def test_unsupported_session_is_needs_code():
    rep = _rep(["No single dominant failure mode; edge (if any) is marginal vs noise."],
               avg_net=-2.0,
               by_session={"asia": {"n": 120, "win_rate": 0.6, "gross_mean": 30.0, "net_mean": 12.0}})
    s = suggest(rep, _spec())
    sess = [x for x in s if x.failure == SESSION_CONCENTRATED]
    assert sess and sess[0].decision == "needs_code" and sess[0].spec is None


def test_at_most_two_suggestions_and_suggested_specs_are_testable():
    rep = _rep(["COSTS DOMINATE: ..."],
               by_session={"london": {"n": 120, "win_rate": 0.6, "gross_mean": 30.0, "net_mean": 12.0}})
    s = suggest(rep, _spec(tf="5m"))
    assert len(s) <= 2
    specs = suggested_specs(rep, _spec(tf="5m"))
    assert all(sp.hash() for sp in specs)  # every test spec is a valid, hashable config
    assert len(specs) == len({sp.hash() for sp in specs})  # deduped
