"""Level construction: entry zone (a RANGE), SL, TP1/TP2/TP3 — entry-anchored.

Geometry rules (Phase 0, fixes the "SL bigger than TP" complaint):

* **Entry-anchored R:R.** Reward:risk is measured from a single ``entry_ref`` — the
  side-aware WORST edge of the entry band (top for a long, bottom for a short) — so
  the displayed R:R can never be better than the realistic fill. The old code
  anchored to ``close`` and overstated reward when filled at the far edge.
* **Safe vs aggressive entry.** ``entry_safe`` is the favorable edge (a limit fill at
  the best price); ``entry_aggressive`` is the worst edge (chasing). R:R is explicit
  for each, and the min-R:R floor uses the BEST case (``rr_safe_tp1``).
* **Pure-ATR by default.** With no structural input the TP/SL *prices* are exact ATR
  multiples (SL = ``sl_atr_mult``*ATR, TP2 = ``tp_atr_mult``*ATR, the label barrier),
  so the calibrated triple-barrier "win" definition still matches the runner shown.
* **Structure-aware (optional).** When confirmed swings / prior-day H-L / liquidity
  pools are passed in, each TP snaps to just *inside* a nearby level (bank profit
  before the obstacle) and the SL tightens to a structural stop if it is closer than
  the ATR stop. These inputs are read from already-causal feature columns at the
  decision bar only — no new look-ahead is introduced.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class Levels:
    entry_low: float
    entry_high: float
    entry_safe: float        # favorable edge: limit fill at the best price
    entry_aggressive: float  # worst edge: chasing the move
    entry_ref: float         # conservative R:R reference (= worst edge)
    sl: float
    tp1: float
    tp2: float
    tp3: float
    rr_tp1: float            # from entry_ref (conservative — the headline number)
    rr_tp2: float
    rr_tp3: float
    rr_safe_tp1: float       # best case (from entry_safe) — drives the min-R:R floor
    min_rr_ok: bool


def _snap_target(base: float, side: int, targets: list[float] | None, atr: float, snap_atr: float) -> float:
    """Pull ``base`` TP to just inside the first nearby obstacle in the trade direction.

    If resistance/support sits *before* the nominal TP, the target must be pulled back
    before that level instead of asking price to trade through it. Farther obstacles
    are considered only within ``snap_atr`` beyond the nominal target.
    """
    if not targets or atr <= 0:
        return base
    window = snap_atr * atr
    buffer = 0.05 * atr  # bank profit slightly before the level
    best = base
    best_level: float | None = None
    for lvl in targets:
        if side > 0:
            if lvl > base + window:
                continue
            if best_level is None or lvl < best_level:
                best_level = lvl
        else:
            if lvl < base - window:
                continue
            if best_level is None or lvl > best_level:
                best_level = lvl
    if best_level is None:
        return best
    return best_level - buffer if side > 0 else best_level + buffer


def build_levels(
    *,
    side: int,
    close: float,
    atr: float,
    sl_atr_mult: float = 1.0,
    tp_atr_mult: float = 2.0,
    tp3_atr_mult: float | None = None,
    entry_band_atr: float = 0.25,
    structural_targets: list[float] | None = None,
    structural_stop: float | None = None,
    snap_atr: float = 0.5,
    min_rr_floor: float = 1.0,
) -> Levels:
    """Construct entry-anchored levels for a long (side=+1) or short (side=-1).

    ``structural_targets`` are candidate take-profit magnets (prices) and
    ``structural_stop`` a candidate stop price; both are optional and only tighten
    the geometry when closer than the ATR defaults.
    """
    if tp3_atr_mult is None:
        tp3_atr_mult = 1.5 * tp_atr_mult
    band = entry_band_atr * atr
    entry_low, entry_high = close - band, close + band
    risk = sl_atr_mult * atr
    tp1_dist = 0.5 * tp_atr_mult * atr
    tp2_dist = tp_atr_mult * atr
    tp3_dist = tp3_atr_mult * atr

    if side > 0:
        entry_safe, entry_aggressive = entry_low, entry_high
        atr_sl = close - risk
        # Tighter stop = closer to entry = HIGHER price for a long, but never above entry.
        sl = atr_sl
        if structural_stop is not None and atr_sl < structural_stop < entry_safe:
            sl = structural_stop
        tp1 = _snap_target(close + tp1_dist, side, structural_targets, atr, snap_atr)
        tp2 = _snap_target(close + tp2_dist, side, structural_targets, atr, snap_atr)
        tp3 = _snap_target(close + tp3_dist, side, structural_targets, atr, snap_atr)
        # Preserve strict ordering after snapping.
        tp2 = max(tp2, tp1 + 1e-9)
        tp3 = max(tp3, tp2 + 1e-9)
        entry_ref = entry_high
    else:
        entry_safe, entry_aggressive = entry_high, entry_low
        atr_sl = close + risk
        sl = atr_sl
        if structural_stop is not None and entry_safe < structural_stop < atr_sl:
            sl = structural_stop
        tp1 = _snap_target(close - tp1_dist, side, structural_targets, atr, snap_atr)
        tp2 = _snap_target(close - tp2_dist, side, structural_targets, atr, snap_atr)
        tp3 = _snap_target(close - tp3_dist, side, structural_targets, atr, snap_atr)
        tp2 = min(tp2, tp1 - 1e-9)
        tp3 = min(tp3, tp2 - 1e-9)
        entry_ref = entry_low

    risk_ref = abs(entry_ref - sl)
    risk_safe = abs(entry_safe - sl)

    def _rr(target: float, anchor: float, r: float) -> float:
        if r <= 0:
            return 0.0
        reward = (target - anchor) if side > 0 else (anchor - target)
        if reward <= 0:
            return 0.0
        return round(reward / r, 10)

    rr_tp1 = _rr(tp1, entry_ref, risk_ref)
    rr_tp2 = _rr(tp2, entry_ref, risk_ref)
    rr_tp3 = _rr(tp3, entry_ref, risk_ref)
    rr_safe_tp1 = _rr(tp1, entry_safe, risk_safe)
    min_rr_ok = rr_safe_tp1 >= min_rr_floor

    return Levels(
        entry_low=entry_low, entry_high=entry_high,
        entry_safe=entry_safe, entry_aggressive=entry_aggressive, entry_ref=entry_ref,
        sl=sl, tp1=tp1, tp2=tp2, tp3=tp3,
        rr_tp1=rr_tp1, rr_tp2=rr_tp2, rr_tp3=rr_tp3,
        rr_safe_tp1=rr_safe_tp1, min_rr_ok=min_rr_ok,
    )
