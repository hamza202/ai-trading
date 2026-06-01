"""Diagnosis -> bounded, executable modification (Phase 5 of the low-TF plan).

The diagnostics module ([diagnostics.py](backend/research/diagnostics.py)) is a *measuring
instrument*: it names the dominant failure mode of a strategy (costs dominate, stops too
tight, targets too far, below breakeven, no gross edge, regime/session concentrated). This
module turns that read-out into ONE or TWO concrete, bounded next experiments — each a
fully-specified :class:`ResearchSpec` the research loop can test, or an explicit "drop this
strategy for this timeframe" / "needs an exit-logic change" verdict.

Design rules (all enforced here, not by convention):

* **Bounded.** At most two suggestions per diagnosis; each knob moves by a single bounded
  step (never an open search). This keeps the cumulative trial count trackable so DSR/PBO
  deflation stays meaningful — the whole point of the bounded loop.
* **Honest about "no edge".** ``NO_GROSS_EDGE`` proposes *dropping* the strategy, never a
  fancier exit. The constitution: when the signal does not predict direction, no exit tweak
  fixes it — the correct deliverable is to stop, not to curve-fit.
* **Executable or explicitly not.** A suggestion either yields a `spec` the loop can run, or
  is flagged ``needs_code`` (the fix is an exit-logic change outside the current grid, e.g.
  breakeven-after-1R) so it is never silently dropped.

This module proposes; it never promotes. Every suggested spec still has to clear the full
gate (purged-CV -> walk-forward -> DSR/PBO -> lockbox) like any other trial.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

from backend.research.spaces import ResearchSpec

# Failure -> machine key. Parsed from the leading token of each diagnosis line so the
# suggestion logic does not depend on the exact prose.
COSTS_DOMINATE = "COSTS_DOMINATE"
STOPS_TOO_TIGHT = "STOPS_TOO_TIGHT"
TARGETS_TOO_FAR = "TARGETS_TOO_FAR"
BELOW_BREAKEVEN = "BELOW_BREAKEVEN"
NO_GROSS_EDGE = "NO_GROSS_EDGE"
SESSION_CONCENTRATED = "SESSION_CONCENTRATED"
REGIME_CONCENTRATED = "REGIME_CONCENTRATED"
MARGINAL = "MARGINAL"

# bounded step caps — a knob never moves past these in one suggestion
_RR_MAX, _RR_MIN = 4.0, 1.0
_TP_MAX, _TP_MIN = 4.0, 1.0
_SL_MAX = 2.5
_Q_MAX = 0.95
_COARSER_TF = {"1m": "5m", "5m": "15m", "15m": "1h"}
_TIMEOUT_FRAC = 0.50      # > half the trades expiring = target unreachable / too far
_SUBGROUP_MIN_N = 40      # a regime/session subgroup needs this many trades to be trusted


@dataclass(frozen=True)
class Suggestion:
    """One proposed next experiment derived from a diagnosis."""

    failure: str               # machine key (COSTS_DOMINATE, ...)
    decision: str              # "test" | "drop" | "needs_code"
    action: str                # human-readable description of the change
    spec: ResearchSpec | None  # concrete config to test, or None (drop / needs_code)

    def to_dict(self) -> dict:
        return {"failure": self.failure, "decision": self.decision, "action": self.action,
                "test_label": self.spec.label() if self.spec is not None else None}


# --------------------------------------------------------------------------- #
# detection helpers (read the diagnostics dict, never the future)
# --------------------------------------------------------------------------- #
def _failure_keys(rep: dict) -> set[str]:
    """Map the human diagnosis lines to machine keys, augmented with outcome/subgroup cues."""
    keys: set[str] = set()
    for line in rep.get("diagnosis", []):
        head = line.split(":", 1)[0].strip().upper()
        if head.startswith("COSTS DOMINATE"):
            keys.add(COSTS_DOMINATE)
        elif head.startswith("STOPS TOO TIGHT"):
            keys.add(STOPS_TOO_TIGHT)
        elif head.startswith("BELOW BREAKEVEN"):
            keys.add(BELOW_BREAKEVEN)
        elif head.startswith("NO GROSS EDGE"):
            keys.add(NO_GROSS_EDGE)
        elif head.startswith("NO SINGLE DOMINANT"):
            keys.add(MARGINAL)
    # timeout-dominated -> targets too far (diagnostics doesn't emit this directly)
    outcomes = rep.get("outcomes", {})
    n = max(int(rep.get("n_trades", 0)), 1)
    if outcomes.get("timeout", 0) / n > _TIMEOUT_FRAC:
        keys.add(TARGETS_TOO_FAR)
    # one subgroup carries the edge while the pool is unprofitable -> concentration
    if rep.get("avg_net", 0.0) <= 0:
        if _positive_subgroup(rep.get("by_session", {})):
            keys.add(SESSION_CONCENTRATED)
        if _positive_subgroup(rep.get("by_regime", {})):
            keys.add(REGIME_CONCENTRATED)
    return keys


def _positive_subgroup(groups: dict) -> tuple[str, dict] | None:
    """Return the best net-positive subgroup with enough trades, else None."""
    best = None
    for name, st in groups.items():
        if st.get("n", 0) >= _SUBGROUP_MIN_N and st.get("net_mean", 0.0) > 0:
            if best is None or st["net_mean"] > best[1]["net_mean"]:
                best = (name, st)
    return best


# --------------------------------------------------------------------------- #
# bounded modifications (each returns a spec or None)
# --------------------------------------------------------------------------- #
def _raise_target(spec: ResearchSpec) -> ResearchSpec:
    if spec.barrier_mode in ("structure", "event"):
        return replace(spec, rr=min(_RR_MAX, spec.rr + 1.0))
    return replace(spec, tp=min(_TP_MAX, round(spec.tp * 1.5, 3)))


def _lower_target(spec: ResearchSpec) -> ResearchSpec:
    if spec.barrier_mode in ("structure", "event"):
        return replace(spec, rr=max(_RR_MIN, spec.rr - 0.5))
    return replace(spec, tp=max(_TP_MIN, round(spec.tp * 0.67, 3)),
                   max_hold=max(8, spec.max_hold // 2))


def _harden_gate(spec: ResearchSpec) -> ResearchSpec:
    return replace(spec, threshold_quantile=min(_Q_MAX, round(spec.threshold_quantile + 0.05, 3)))


def _session_gate_for(name: str) -> str | None:
    n = name.lower()
    if n in ("london", "overlap"):
        return "london_overlap"
    if n == "newyork":
        return "newyork"
    return None  # 'asia' / 'none' have no supported causal gate


def _regime_gate_for(groups: dict) -> str | None:
    pos = _positive_subgroup(groups)
    if not pos:
        return None
    code = pos[0]
    # regime_code: 0=ranging, 1=trending, 2=high_vol (see event_filters)
    if code in ("1", "1.0"):
        return "trending"
    if code in ("0", "0.0"):
        return "ranging"
    return "exclude_high_vol"  # the edge lives outside high-vol


# --------------------------------------------------------------------------- #
# public API
# --------------------------------------------------------------------------- #
def suggest(rep: dict, spec: ResearchSpec) -> list[Suggestion]:
    """Turn one diagnosis (``rep`` from :func:`analyze_strategy`) into <=2 bounded next steps.

    Priority: a missing/no-edge read-out short-circuits to a single DROP — there is nothing
    to retune. Otherwise the dominant cost/exit failure yields one modified spec, plus at
    most one secondary (a concentration filter), keeping the trial budget bounded.
    """
    if rep.get("error"):
        return [Suggestion(NO_GROSS_EDGE, "drop",
                           f"no resolvable trades ({rep['error']}); drop {spec.primary} on "
                           f"{spec.timeframe}.", None)]
    keys = _failure_keys(rep)

    # 1) NO GROSS EDGE dominates everything: stop, do not retune the exit.
    if NO_GROSS_EDGE in keys:
        return [Suggestion(NO_GROSS_EDGE, "drop",
                           f"entries have non-positive gross expectancy on {spec.timeframe}; "
                           f"drop {spec.primary} here — no exit/stop tweak recovers a missing "
                           f"directional edge.", None)]

    out: list[Suggestion] = []

    # 2) primary cost/exit failure -> one bounded spec change
    if COSTS_DOMINATE in keys:
        mod = _harden_gate(_raise_target(spec))
        out.append(Suggestion(COSTS_DOMINATE, "test",
                              "move is small vs round-trip cost: raise the target and harden "
                              "the confidence gate (fewer, higher-quality trades).", mod))
        if spec.timeframe in _COARSER_TF:
            coarser = replace(spec, timeframe=_COARSER_TF[spec.timeframe])
            out.append(Suggestion(COSTS_DOMINATE, "test",
                                  f"costs hit {spec.timeframe} hardest: retest the same logic on "
                                  f"{coarser.timeframe} (use {spec.timeframe} as execution only).",
                                  coarser))
    elif TARGETS_TOO_FAR in keys:
        out.append(Suggestion(TARGETS_TOO_FAR, "test",
                              "majority of trades time out: bring the target closer and shorten "
                              "the max hold so winners are reachable.", _lower_target(spec)))
    elif STOPS_TOO_TIGHT in keys:
        if spec.barrier_mode == "atr":
            out.append(Suggestion(STOPS_TOO_TIGHT, "test",
                                  ">40% of losers reached +1R before reversing: widen the stop.",
                                  replace(spec, sl=min(_SL_MAX, round(spec.sl * 1.5, 3)))))
        else:
            out.append(Suggestion(STOPS_TOO_TIGHT, "needs_code",
                                  "losers were in profit before stopping out: add a breakeven-"
                                  "after-1R or partial-exit rule (not expressible as a grid knob).",
                                  None))
    elif BELOW_BREAKEVEN in keys:
        out.append(Suggestion(BELOW_BREAKEVEN, "test",
                              "win rate below the breakeven required for this R:R: harden the "
                              "confidence gate to isolate a higher-edge subset.", _harden_gate(spec)))

    # 3) at most one secondary: a concentration filter (only if not already filtered)
    if len(out) < 2:
        if SESSION_CONCENTRATED in keys and spec.session_gate is None:
            sub = _positive_subgroup(rep.get("by_session", {}))
            gate = _session_gate_for(sub[0]) if sub else None
            if gate is not None:
                out.append(Suggestion(SESSION_CONCENTRATED, "test",
                                      f"edge concentrates in the {sub[0]} session: restrict to it "
                                      f"with session_gate={gate}.", replace(spec, session_gate=gate)))
            elif sub is not None:
                out.append(Suggestion(SESSION_CONCENTRATED, "needs_code",
                                      f"edge concentrates in the {sub[0]} session, which has no "
                                      f"supported causal gate yet.", None))
        elif REGIME_CONCENTRATED in keys and spec.regime_gate is None:
            gate = _regime_gate_for(rep.get("by_regime", {}))
            if gate is not None:
                out.append(Suggestion(REGIME_CONCENTRATED, "test",
                                      f"edge concentrates in one regime: restrict with "
                                      f"regime_gate={gate}.", replace(spec, regime_gate=gate)))

    if not out:
        out.append(Suggestion(MARGINAL, "test",
                              "no dominant failure mode; edge is marginal vs noise. Harden the "
                              "gate and re-test, else retire.", _harden_gate(spec)))
    return out[:2]


def suggested_specs(rep: dict, spec: ResearchSpec) -> list[ResearchSpec]:
    """Just the concrete test configs (decision == 'test'), deduped by hash."""
    seen, specs = set(), []
    for s in suggest(rep, spec):
        if s.decision == "test" and s.spec is not None and s.spec.hash() not in seen:
            seen.add(s.spec.hash())
            specs.append(s.spec)
    return specs


def render_suggestions(spec: ResearchSpec, rep: dict, suggestions: list[Suggestion]) -> str:
    """Markdown report: the diagnosed strategy, why it failed, and the next bounded step(s)."""
    lines = [f"## Suggestion report — {spec.label()}", ""]
    if rep.get("error"):
        lines.append(f"- diagnosis: **{rep['error']}**")
    else:
        lines += [f"- trades: {rep.get('n_trades')}  win_rate: {rep.get('win_rate')}  "
                  f"net/trade: {rep.get('avg_net')}  profit_factor: {rep.get('profit_factor')}",
                  f"- breakeven_win_rate: {rep.get('breakeven_win_rate')}  "
                  f"edge_over_breakeven: {rep.get('edge_over_breakeven')}  "
                  f"cost_to_gross: {rep.get('cost_to_gross')}",
                  "- diagnosis:"]
        lines += [f"    - {d}" for d in rep.get("diagnosis", [])]
    lines += ["", "### Proposed next step(s)"]
    for s in suggestions:
        tag = {"test": "TEST", "drop": "DROP", "needs_code": "NEEDS CODE"}[s.decision]
        lines.append(f"- **[{tag}] {s.failure}** — {s.action}")
        if s.spec is not None:
            lines.append(f"    - test config: `{s.spec.label()}`")
    return "\n".join(lines)
