"""The bounded search space for the research loop.

Bounded ON PURPOSE: DSR/PBO deflation is only meaningful if the number of trials stays
trackable. Each round widens the hypothesis space (it does not re-roll the same one),
and every config evaluated counts as a trial for the cumulative DSR benchmark.

The named feature subsets are the single source of truth, reused by ``edge_search.py``
and ``walkforward_4h.py`` so the definitions cannot drift apart.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from backend.features.registry import feature_columns
from backend.labeling.triple_barrier import BarrierConfig
from backend.research.event_filters import make_event_filter
from backend.research.walk_forward import spec_hash

_ALL = feature_columns()


def _is(c: str, *prefixes: str) -> bool:
    return any(c.startswith(p) for p in prefixes)


_FUSION_PREFIXES = ("trend_", "mom_", "volx_", "pa_", "htf_")
_SMCX = ["smc_equal_highs", "smc_equal_lows", "liq_fake_breakout"]
_CTX = [c for c in _ALL if c.startswith("ctx_")]
_VWAP = [c for c in _ALL if c.startswith("vwap_")]
_NEWDATA = [c for c in _ALL if c.startswith("macro_") or c.startswith("fund_")]
_FUSION_PLUS = (*_FUSION_PREFIXES, "ctx_", "vwap_", "macro_", "fund_")
_LEGACY = [c for c in _ALL if not (_is(c, *_FUSION_PLUS) or c in set(_SMCX))]
_MOM = [c for c in _ALL if c.startswith("mom_")]
_MTF = [c for c in _ALL if c.startswith("htf_")]
_LEAN = _LEGACY + _MOM + _MTF + [c for c in _SMCX if c in _ALL]

_SETS: dict[str, list[str]] = {
    "full": list(_ALL),
    "legacy": _LEGACY,
    "legacy+mom": _LEGACY + _MOM,
    "lean": _LEAN,
    # Round-4 hypothesis: do the new context features add OOS edge on top of lean?
    "lean+ctx": _LEAN + _CTX,
    # Round-8: add the VWAP family too.
    "lean+ctx+vwap": _LEAN + _CTX + _VWAP,
    # New-data set: everything + macro/fundamental (the real new-signal lever, once ingested).
    "lean+ctx+vwap+fund": _LEAN + _CTX + _VWAP + _NEWDATA,
}


def feature_set(name: str) -> list[str]:
    """Return the named feature subset (validated against the live registry)."""
    if name not in _SETS:
        raise KeyError(f"unknown feature set {name!r}; have {list(_SETS)}")
    return list(_SETS[name])


def feature_set_names() -> list[str]:
    return list(_SETS)


@dataclass(frozen=True)
class ResearchSpec:
    """One point in the search space — a fully-specified, hashable research config."""

    timeframe: str
    primary: str
    feature_set_name: str
    tp: float
    sl: float
    max_hold: int
    threshold_quantile: float
    model: str = "gbm"
    calib_method: str = "isotonic"
    # round-2+ causal event pre-filters (all None/False in round 1)
    regime_gate: str | None = None
    session_gate: str | None = None
    require_htf_align: bool = False
    max_atr_z: float | None = None
    vwap_align: bool = False
    adx_min: float | None = None
    ha_confirm: bool = False
    # round-19 LLM-loss-review entry filters (see docs/STRATEGY_CHANGES.md)
    block_rsi_extreme: bool = False        # T1: drop LONG rsi>=70 / SHORT rsi<=30
    max_preentry_move_atr: float | None = None  # T2: drop chased moves (>N ATR in dir, prior 10 bars)
    block_dead_range: bool = False         # T3: drop ranging regime & below-avg vol
    event_gate: str | None = None          # A1: 'avoid'/'only' high-impact macro window (needs calendar)
    # exit: "atr" = fixed ATR-multiple barriers; "structure" = dynamic stop behind the
    # recent swing with target = rr x risk.
    barrier_mode: str = "atr"
    rr: float = 2.0
    breakeven_r: float | None = None       # T5: move SL to entry once +breakeven_r favourable

    def barrier_cfg(self) -> BarrierConfig:
        return BarrierConfig(self.tp, self.sl, self.max_hold)

    def features(self) -> list[str]:
        return feature_set(self.feature_set_name)

    def primary_kwargs(self) -> dict:
        """Kwargs passed to ``primary_events`` (strategy-specific params)."""
        if self.primary == "orb":
            return {"orb_rr": self.rr}
        if self.primary == "synth2":
            return {"rr": self.rr}
        return {}

    def filter_config(self) -> dict:
        return {"regime_gate": self.regime_gate, "session_gate": self.session_gate,
                "require_htf_align": self.require_htf_align, "max_atr_z": self.max_atr_z,
                "vwap_align": self.vwap_align, "adx_min": self.adx_min, "ha_confirm": self.ha_confirm,
                "block_rsi_extreme": self.block_rsi_extreme,
                "max_preentry_move_atr": self.max_preentry_move_atr,
                "block_dead_range": self.block_dead_range,
                "event_gate": self.event_gate}

    def event_filter(self):
        return make_event_filter(regime_gate=self.regime_gate, session_gate=self.session_gate,
                                 require_htf_align=self.require_htf_align, max_atr_z=self.max_atr_z,
                                 vwap_align=self.vwap_align, adx_min=self.adx_min, ha_confirm=self.ha_confirm,
                                 block_rsi_extreme=self.block_rsi_extreme,
                                 max_preentry_move_atr=self.max_preentry_move_atr,
                                 block_dead_range=self.block_dead_range, event_gate=self.event_gate)

    def hash(self) -> str:
        # breakeven_r is an EXIT overlay (not an event filter) but must enter the hash so a
        # breakeven variant is a distinct trial in the DSR population.
        fc = {**self.filter_config(), "barrier_mode": self.barrier_mode, "rr": self.rr,
              "breakeven_r": self.breakeven_r}
        return spec_hash(
            timeframe=self.timeframe, primary=self.primary, feature_subset=self.features(),
            barrier_cfg=self.barrier_cfg(), threshold_quantile=self.threshold_quantile,
            model=self.model, calib_method=self.calib_method, event_kwargs=fc,
        )

    def label(self) -> str:
        rr = (f"struct-RR{self.rr:g}" if self.barrier_mode == "structure"
              else f"{self.tp:g}/{self.sl:g}/{self.max_hold}")
        flt = []
        if self.regime_gate:
            flt.append(self.regime_gate)
        if self.session_gate:
            flt.append(self.session_gate)
        if self.require_htf_align:
            flt.append("htf-align")
        if self.max_atr_z is not None:
            flt.append(f"z<={self.max_atr_z:g}")
        if self.vwap_align:
            flt.append("vwap")
        if self.adx_min is not None:
            flt.append(f"adx>={self.adx_min:g}")
        if self.ha_confirm:
            flt.append("HA")
        if self.block_rsi_extreme:
            flt.append("noRSIext")
        if self.max_preentry_move_atr is not None:
            flt.append(f"preMove<={self.max_preentry_move_atr:g}")
        if self.block_dead_range:
            flt.append("noDeadRange")
        if self.event_gate:
            flt.append(f"evt-{self.event_gate}")
        if self.breakeven_r is not None:
            flt.append(f"BE@{self.breakeven_r:g}R")
        extra = (" +" + "+".join(flt)) if flt else ""
        return f"{self.timeframe}/{self.primary}/{self.feature_set_name}/RR={rr}/q={self.threshold_quantile:g}{extra}"


_PRIMARIES = ["breakout", "trend", "bos", "sweep", "pullback"]

# Round 1 (baseline, no filters) full grid.
_R1_BARRIERS = [(2.0, 1.0, 24), (1.5, 1.0, 24), (3.0, 1.5, 24), (2.0, 1.0, 12)]
_R1_QUANTILES = [0.75, 0.85]

# Rounds 2-3 are CURATED, not full grids: the Round-1 finding (gross edge < cost,
# fold-fragile) says the lever is fewer/higher-quality trades. So we fix the most
# selective threshold (top-15%) and the feature set that ablation favoured ("lean",
# which carries the only positive contributor, momentum), use asymmetric reward:risk
# barriers, and vary the causal event filters. This keeps the trial count bounded so
# DSR/PBO deflation stays meaningful.
_R23_BARRIERS = [(2.0, 1.0, 24), (3.0, 1.0, 24), (3.0, 1.5, 24)]
_FILTERS = [
    {"regime_gate": "exclude_high_vol"},
    {"session_gate": "london_overlap"},
    {"require_htf_align": True},
    # maximum confluence — trade only WITH the HTF trend, in the high-liquidity window,
    # away from news-blown volatility. The hypothesis with the best shot at gross > cost.
    {"regime_gate": "exclude_high_vol", "session_gate": "london_overlap",
     "require_htf_align": True, "max_atr_z": 3.0},
]


def _filtered_specs(timeframes: list[str]) -> list[ResearchSpec]:
    specs: list[ResearchSpec] = []
    for tf in timeframes:
        for prim in _PRIMARIES:
            for (tp, sl, mh) in _R23_BARRIERS:
                for flt in _FILTERS:
                    specs.append(ResearchSpec(
                        timeframe=tf, primary=prim, feature_set_name="lean",
                        tp=tp, sl=sl, max_hold=mh, threshold_quantile=0.85, **flt,
                    ))
    return specs


def round_specs(round_idx: int, feature_sets: list[str] | None = None) -> list[ResearchSpec]:
    """Specs for a research round.

    R1 = unfiltered baseline (4h/1h/15m, done). R2 = curated causal filters on the same
    higher timeframes (fewer, higher-quality trades). R3 = the same filtered hypotheses
    on the fast scalping frames (15m/5m/1m), where costs are highest and edge least
    likely — included because the user wants every timeframe tested honestly."""
    if round_idx == 1:
        fsets = feature_sets or ["full", "legacy", "legacy+mom", "lean"]
        return [ResearchSpec(timeframe=tf, primary=prim, feature_set_name=fs,
                             tp=tp, sl=sl, max_hold=mh, threshold_quantile=q)
                for tf in ["4h", "1h", "15m"] for prim in _PRIMARIES for fs in fsets
                for (tp, sl, mh) in _R1_BARRIERS for q in _R1_QUANTILES]
    if round_idx == 2:
        return _filtered_specs(["4h", "1h", "15m"])
    if round_idx == 3:
        return _filtered_specs(["15m", "5m", "1m"])
    if round_idx == 4:
        # Test the NEW context features (lean+ctx, full) on 4h/1h/15m, raw and at full
        # confluence. Hypothesis: the cyclical clock / range-position / round-number / HTF
        # RSI lift OOS edge above the AUC~0.50 ceiling the original 54 features hit.
        full_confluence = {"regime_gate": "exclude_high_vol", "session_gate": "london_overlap",
                           "require_htf_align": True, "max_atr_z": 3.0}
        specs = []
        for tf in ["4h", "1h", "15m"]:
            for prim in _PRIMARIES:
                for fs in ["lean+ctx", "full"]:
                    for (tp, sl, mh) in _R23_BARRIERS:
                        for flt in [{}, full_confluence]:
                            specs.append(ResearchSpec(
                                timeframe=tf, primary=prim, feature_set_name=fs,
                                tp=tp, sl=sl, max_hold=mh, threshold_quantile=0.85, **flt,
                            ))
        return specs
    if round_idx == 5:
        # Comprehensive LOW-TIMEFRAME round (run with a shorter holdout + own lockbox, now
        # that 15m/5m have deep history). All strategies incl. the new mean-reversion
        # rsi_revert, lean and lean+ctx, asymmetric barriers, raw vs full confluence.
        full_confluence = {"regime_gate": "exclude_high_vol", "session_gate": "london_overlap",
                           "require_htf_align": True, "max_atr_z": 3.0}
        prims = _PRIMARIES + ["rsi_revert"]
        specs = []
        for tf in ["15m", "5m", "1m"]:
            for prim in prims:
                for fs in ["lean", "lean+ctx"]:
                    for (tp, sl, mh) in _R23_BARRIERS:
                        for flt in [{}, full_confluence]:
                            specs.append(ResearchSpec(
                                timeframe=tf, primary=prim, feature_set_name=fs,
                                tp=tp, sl=sl, max_hold=mh, threshold_quantile=0.85, **flt,
                            ))
        return specs
    if round_idx == 6:
        # User-requested SMC/oscillator scalping strategies with a DYNAMIC structure stop
        # (SL behind the recent swing, target = rr x risk), on the fast timeframes.
        full_confluence = {"regime_gate": "exclude_high_vol", "session_gate": "london_overlap",
                           "require_htf_align": True, "max_atr_z": 3.0}
        prims = ["ema_stoch", "bb_rsi", "liq_grab", "ob_fvg", "confluence", "rsi_revert"]
        specs = []
        for tf in ["15m", "5m", "1m"]:
            for prim in prims:
                for rr in [2.0, 3.0]:
                    for flt in [{}, full_confluence]:
                        specs.append(ResearchSpec(
                            timeframe=tf, primary=prim, feature_set_name="lean+ctx",
                            tp=2.0, sl=1.0, max_hold=24, threshold_quantile=0.85,
                            barrier_mode="structure", rr=rr, **flt,
                        ))
        return specs
    if round_idx == 7:
        # NEW designed strategy: Session Opening-Range Breakout with measured event SL/TP
        # (SL = opposite OR edge, TP = orb_rr x OR height — sized to clear costs). AI
        # meta-model gates which breakouts to take; tested raw and HTF-aligned.
        htf_align = {"require_htf_align": True}
        specs = []
        for tf in ["15m", "5m", "1m"]:
            for orb_rr in [1.5, 2.5]:
                for fs in ["lean", "lean+ctx"]:
                    for flt in [{}, htf_align]:
                        specs.append(ResearchSpec(
                            timeframe=tf, primary="orb", feature_set_name=fs,
                            tp=2.0, sl=1.0, max_hold=48, threshold_quantile=0.85,
                            barrier_mode="event", rr=orb_rr, **flt,
                        ))
        return specs
    if round_idx == 8:
        # Web-researched indicators not previously tested: VWAP-band mean-reversion and the
        # Supertrend+ADX+EMA200 "high win rate" recipe. Structure stop, VWAP features added.
        htf_align = {"require_htf_align": True}
        specs = []
        for tf in ["15m", "5m", "1m"]:
            for prim in ["vwap_revert", "supertrend_adx"]:
                for rr in [2.0, 3.0]:
                    for flt in [{}, htf_align]:
                        specs.append(ResearchSpec(
                            timeframe=tf, primary=prim, feature_set_name="lean+ctx+vwap",
                            tp=2.0, sl=1.0, max_hold=24, threshold_quantile=0.85,
                            barrier_mode="structure", rr=rr, **flt,
                        ))
        return specs
    if round_idx == 9:
        # Diagnostic-driven improvement of `confluence` (the only strategy with positive
        # RAW gross on research data, but timeout-dominated at RR2). Hypotheses from the
        # post-mortem: (a) smaller, more-reachable target (RR 1.0/1.5) converts timeouts;
        # (b) a harder AI confidence gate (top 5-10%) isolates a higher-edge subset.
        specs = []
        for tf in ["5m", "15m"]:
            for rr in [1.0, 1.5]:
                for q in [0.90, 0.95]:
                    for flt in [{}, {"regime_gate": "exclude_high_vol"}]:
                        specs.append(ResearchSpec(
                            timeframe=tf, primary="confluence", feature_set_name="lean+ctx+vwap",
                            tp=2.0, sl=1.0, max_hold=24, threshold_quantile=q,
                            barrier_mode="structure", rr=rr, **flt,
                        ))
        return specs
    if round_idx == 10:
        # The web "secret" combo: Waddah Attar Explosion + TTM Squeeze release momentum
        # breakout, with structure stop + RR target. Raw and HTF-aligned.
        htf_align = {"require_htf_align": True}
        specs = []
        for tf in ["15m", "5m", "1m"]:
            for rr in [2.0, 3.0]:
                for flt in [{}, htf_align]:
                    specs.append(ResearchSpec(
                        timeframe=tf, primary="wae_squeeze", feature_set_name="lean+ctx+vwap",
                        tp=2.0, sl=1.0, max_hold=24, threshold_quantile=0.85,
                        barrier_mode="structure", rr=rr, **flt,
                    ))
        return specs
    if round_idx == 11:
        # The SYNTHESIZED strategy, built from the cross-strategy diagnosis (momentum-
        # breakout + London + live volatility). Test across targets/selectivity, structure
        # stop, raw and HTF-aligned. The honest test of "best entry from all learnings".
        htf_align = {"require_htf_align": True}
        specs = []
        for tf in ["5m", "15m"]:
            for rr in [1.5, 2.0, 3.0]:
                for q in [0.85, 0.90]:
                    for flt in [{}, htf_align]:
                        specs.append(ResearchSpec(
                            timeframe=tf, primary="synth", feature_set_name="lean+ctx+vwap",
                            tp=2.0, sl=1.0, max_hold=24, threshold_quantile=q,
                            barrier_mode="structure", rr=rr, **flt,
                        ))
        return specs
    if round_idx == 12:
        # CRT (Candle Range Theory): sweep a reference-range extreme, reverse, target the
        # opposite extreme — measured event SL/TP. All timeframes.
        specs = []
        for tf in ["4h", "1h", "15m", "5m", "1m"]:
            for rl in [12, 20]:
                for flt in [{}, {"session_gate": "london_overlap"}]:
                    specs.append(ResearchSpec(
                        timeframe=tf, primary="crt", feature_set_name="lean+ctx+vwap",
                        tp=2.0, sl=1.0, max_hold=24, threshold_quantile=0.85,
                        barrier_mode="event", **flt))
        return specs
    if round_idx == 13:
        # ICT: killzone liquidity sweep + FVG + displacement, structure stop + RR target.
        specs = []
        for tf in ["4h", "1h", "15m", "5m", "1m"]:
            for rr in [2.0, 3.0]:
                for flt in [{}, {"require_htf_align": True}]:
                    specs.append(ResearchSpec(
                        timeframe=tf, primary="ict", feature_set_name="lean+ctx+vwap",
                        tp=2.0, sl=1.0, max_hold=24, threshold_quantile=0.85,
                        barrier_mode="structure", rr=rr, **flt))
        return specs
    if round_idx == 14:
        # Reversal-momentum on Heikin-Ashi: the new ha_reversal AND the Tha'al Classic
        # (thaal_ha_atr) indicator from the user's video. Structure stop + RR target, all TFs.
        specs = []
        for tf in ["4h", "1h", "15m", "5m", "1m"]:
            for prim in ["ha_reversal", "thaal_ha_atr"]:
                for rr in [2.0, 3.0]:
                    specs.append(ResearchSpec(
                        timeframe=tf, primary=prim, feature_set_name="lean+ctx+vwap",
                        tp=2.0, sl=1.0, max_hold=24, threshold_quantile=0.85,
                        barrier_mode="structure", rr=rr))
        return specs
    if round_idx == 15:
        # Refined synth: pullback-to-value entry zone + measured squeeze-edge stop (event
        # SL/TP). Compared against more/less patient pullbacks and RR targets.
        specs = []
        for tf in ["5m", "15m", "1h"]:
            for rr in [1.5, 2.0, 3.0]:
                specs.append(ResearchSpec(
                    timeframe=tf, primary="synth2", feature_set_name="lean+ctx+vwap",
                    tp=2.0, sl=1.0, max_hold=24, threshold_quantile=0.85,
                    barrier_mode="event", rr=rr))
        return specs
    if round_idx == 16:
        # Multi-combination MERGE: higher-frequency momentum bases (positive gross) +
        # Heikin-Ashi entry confirmation (user: "the problem is the entry") + VWAP / ADX /
        # HTF / session confluence. Structure stop. Hunts for a combo that clears the gate.
        combos = [
            {"ha_confirm": True},
            {"ha_confirm": True, "vwap_align": True},
            {"ha_confirm": True, "adx_min": 25.0},
            {"ha_confirm": True, "vwap_align": True, "require_htf_align": True,
             "session_gate": "london_overlap"},
        ]
        specs = []
        for tf in ["5m", "15m"]:
            for base in ["confluence", "ema_stoch", "breakout"]:
                for flt in combos:
                    specs.append(ResearchSpec(
                        timeframe=tf, primary=base, feature_set_name="lean+ctx+vwap",
                        tp=2.0, sl=1.0, max_hold=24, threshold_quantile=0.85,
                        barrier_mode="structure", rr=2.0, **flt))
        return specs
    if round_idx == 17:
        # New-DATA round: the best entry stacks with macro + fundamental (FRED) features.
        # Inert until fetch_fundamentals.py is run; then this is where new signal can show.
        specs = []
        for tf in ["5m", "15m", "1h"]:
            for base in ["confluence_ha", "confluence", "breakout"]:
                for flt in [{}, {"ha_confirm": True}]:
                    specs.append(ResearchSpec(
                        timeframe=tf, primary=base, feature_set_name="lean+ctx+vwap+fund",
                        tp=2.0, sl=1.0, max_hold=24, threshold_quantile=0.85,
                        barrier_mode="structure", rr=2.0, **flt))
        return specs
    if round_idx == 18:
        # Phase-6 focused LOW-TF round: only the measured-level strategies that emit an
        # entry ZONE + their own SL/TP (orb/crt/synth2), plus VWAP mean-reversion. The
        # diagnosis says the lever on fast frames is fewer, better-located, cost-clearing
        # trades — so: a harder gate (top 10%), high-win-rate-friendly RR profiles BUT only
        # accepted if they clear the (now per-TF, stricter) cost cushion, and a strict
        # bias->execution hierarchy: 15m chooses the setup, 5m needs HTF alignment, 1m is
        # execution-only (HTF-aligned, never a standalone setup). Bounded by construction.
        specs: list[ResearchSpec] = []
        # 15m — setup selection, measured event SL/TP, hard gate.
        for prim in ["orb", "crt", "synth2"]:  # all three carry their own measured SL/TP
            for rr in [1.5, 2.0]:
                specs.append(ResearchSpec(
                    timeframe="15m", primary=prim, feature_set_name="lean+ctx+vwap",
                    tp=2.0, sl=1.0, max_hold=48, threshold_quantile=0.90,
                    barrier_mode="event", rr=rr))
        # 15m VWAP revert with structure stop (location-based mean reversion).
        specs.append(ResearchSpec(
            timeframe="15m", primary="vwap_revert", feature_set_name="lean+ctx+vwap",
            tp=2.0, sl=1.0, max_hold=24, threshold_quantile=0.90, barrier_mode="structure", rr=2.0))
        # 5m — same measured strategies but REQUIRE higher-timeframe alignment (bias filter).
        for prim in ["orb", "crt", "synth2"]:
            specs.append(ResearchSpec(
                timeframe="5m", primary=prim, feature_set_name="lean+ctx+vwap",
                tp=2.0, sl=1.0, max_hold=48, threshold_quantile=0.90,
                barrier_mode="event", rr=2.0, require_htf_align=True))
        # 1m — execution-only: only HTF-aligned measured breakouts, hardest gate. Never
        # promoted as a standalone champion (continuous_train enforces that separately).
        for prim in ["orb", "crt"]:
            specs.append(ResearchSpec(
                timeframe="1m", primary=prim, feature_set_name="lean+ctx+vwap",
                tp=2.0, sl=1.0, max_hold=60, threshold_quantile=0.95,
                barrier_mode="event", rr=2.0, require_htf_align=True))
        return specs
    if round_idx == 19:
        # Round 19 — test the LLM per-trade loss-review modifications on the exact strategy it
        # analyzed (5m confluence_ha, structure SL/TP, lean+ctx+vwap, q=0.85). See
        # docs/reports/llm-loss-review-5m-confluence_ha.md + docs/STRATEGY_CHANGES.md. The LLM
        # found 68.5% of losses were ENTRY problems (choppiness/wrong_direction/late_entry).
        # Each variant is ONE bounded hypothesis; combos test whether they stack. Honest prior:
        # the LLM rated all of these "harm_reduction, not edge" — the gate decides.
        base = dict(timeframe="5m", primary="confluence_ha", feature_set_name="lean+ctx+vwap",
                    tp=2.0, sl=1.0, max_hold=24, threshold_quantile=0.85, barrier_mode="structure")
        return [
            ResearchSpec(**base, rr=2.0),                                  # baseline (anchor)
            ResearchSpec(**base, rr=2.0, block_rsi_extreme=True),          # T1
            ResearchSpec(**base, rr=2.0, max_preentry_move_atr=2.0),       # T2
            ResearchSpec(**base, rr=2.0, block_dead_range=True),           # T3
            ResearchSpec(**base, rr=2.0, max_atr_z=3.0),                   # A2 (tail risk)
            ResearchSpec(**base, rr=1.0),                                  # T4a
            ResearchSpec(**base, rr=1.5),                                  # T4b
            ResearchSpec(**base, rr=2.0, breakeven_r=0.8),                 # T5
            ResearchSpec(**base, rr=2.0, block_rsi_extreme=True,
                         max_preentry_move_atr=2.0, block_dead_range=True),  # entry combo
            ResearchSpec(**base, rr=1.5, block_rsi_extreme=True, block_dead_range=True),  # entry+rr
            ResearchSpec(**base, rr=1.5, block_rsi_extreme=True, max_preentry_move_atr=2.0,
                         block_dead_range=True, max_atr_z=3.0, breakeven_r=0.8),  # full stack
        ]
    if round_idx == 20:
        # Round 20 — THE EXTERNAL-SIGNAL TEST. The fund_* features (AV nominal-10Y real-yield
        # proxy + dollar) are now populated. This re-runs the analyzed strategy WITH them
        # (feature_set 'lean+ctx+vwap+fund') so the gate decides whether an external directional
        # signal breaks the OHLCV NO_EDGE wall. Contrast: round 19's lean+ctx+vwap (no fund) was
        # NO_EDGE (5m net ~-27). Bounded; 15m included because edge is easiest there first.
        fs = "lean+ctx+vwap+fund"
        specs = [
            ResearchSpec(timeframe="5m", primary="confluence_ha", feature_set_name=fs,
                         tp=2.0, sl=1.0, max_hold=24, threshold_quantile=0.85, barrier_mode="structure", rr=2.0),
            ResearchSpec(timeframe="5m", primary="confluence_ha", feature_set_name=fs,
                         tp=2.0, sl=1.0, max_hold=24, threshold_quantile=0.85, barrier_mode="structure", rr=1.5),
            ResearchSpec(timeframe="5m", primary="confluence_ha", feature_set_name=fs,
                         tp=2.0, sl=1.0, max_hold=24, threshold_quantile=0.85, barrier_mode="structure", rr=2.0,
                         block_rsi_extreme=True, block_dead_range=True),  # fund + best round-19 entry filters
            ResearchSpec(timeframe="15m", primary="confluence_ha", feature_set_name=fs,
                         tp=2.0, sl=1.0, max_hold=24, threshold_quantile=0.85, barrier_mode="structure", rr=2.0),
            ResearchSpec(timeframe="15m", primary="confluence_ha", feature_set_name=fs,
                         tp=2.0, sl=1.0, max_hold=24, threshold_quantile=0.90, barrier_mode="structure", rr=2.0),
        ]
        return specs
    if round_idx == 21:
        # Round 21 — EVENT-TIMING test (the intraday external signal). REQUIRES an ingested
        # economic calendar (mql5/ExportEconomicCalendar.mq5 -> ingest_macro.py) so macro_in_window
        # is live; with no calendar these are no-ops/degenerate. Tests the LLM's A1 both ways:
        # 'avoid' = skip +/-window around high-impact events (dodge news_spike); 'only' = trade
        # ONLY in those windows (the volatile, possibly-tradeable regime). On 5m + 15m.
        fs = "lean+ctx+vwap+fund"
        specs = []
        for tf in ("5m", "15m"):
            for gate in ("avoid", "only"):
                specs.append(ResearchSpec(
                    timeframe=tf, primary="confluence_ha", feature_set_name=fs,
                    tp=2.0, sl=1.0, max_hold=24, threshold_quantile=0.85,
                    barrier_mode="structure", rr=2.0, event_gate=gate))
        return specs
    raise KeyError(f"no round {round_idx}; have [1..21]")


def available_rounds() -> list[int]:
    return [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21]
