"""Phase 0 geometry tests: levels are entry-anchored, carry TP3 + safe/aggressive
entries, expose a min-R:R floor, and snap targets toward real structure — all while
the default (no structural input) path stays at pure ATR multiples so the calibrated
triple-barrier label (TP = tp_atr_mult*ATR) still matches the displayed runner.
"""

from backend.engine.levels import build_levels


# -- entry-anchored R:R (the SL>TP complaint) --------------------------------- #

def test_rr_is_anchored_to_entry_ref_not_close():
    """Reported R:R must use the side-aware WORST edge of the entry band, so the
    number shown can never be better than the realistic fill (the old close-anchored
    R:R overstated reward when filled at the far edge)."""
    lv = build_levels(side=1, close=100.0, atr=2.0, sl_atr_mult=1.0, tp_atr_mult=2.0,
                      entry_band_atr=0.25)
    # LONG worst fill = top of the zone.
    assert lv.entry_ref == lv.entry_high
    risk = lv.entry_ref - lv.sl
    assert lv.rr_tp1 == round((lv.tp1 - lv.entry_ref) / risk, 10)
    assert lv.rr_tp2 == round((lv.tp2 - lv.entry_ref) / risk, 10)
    # Conservative R:R is strictly below the naive close-anchored R:R.
    naive_rr_tp2 = (lv.tp2 - 100.0) / (100.0 - lv.sl)
    assert lv.rr_tp2 < naive_rr_tp2


def test_short_entry_ref_is_low_edge():
    lv = build_levels(side=-1, close=100.0, atr=2.0, sl_atr_mult=1.0, tp_atr_mult=2.0)
    assert lv.entry_ref == lv.entry_low      # SHORT worst fill = bottom of the zone
    assert lv.sl > lv.entry_ref > lv.tp1 > lv.tp2 > lv.tp3


# -- TP3 + ordering ----------------------------------------------------------- #

def test_tp3_added_and_ordered_long():
    lv = build_levels(side=1, close=100.0, atr=2.0, sl_atr_mult=1.0, tp_atr_mult=2.0)
    assert lv.sl < lv.entry_low < lv.entry_high < lv.tp1 < lv.tp2 < lv.tp3
    assert lv.rr_tp1 < lv.rr_tp2 < lv.rr_tp3


def test_default_tp_prices_stay_pure_atr_multiples():
    """No structural input => TP/SL PRICES equal pure ATR multiples (label parity)."""
    lv = build_levels(side=1, close=100.0, atr=2.0, sl_atr_mult=1.0, tp_atr_mult=1.5)
    assert lv.sl == 98.0                       # close - 1.0*ATR
    assert lv.tp1 == 101.5                      # close + 0.5*1.5*ATR
    assert lv.tp2 == 103.0                      # close + 1.5*ATR
    assert lv.tp3 == 100.0 + 1.5 * 1.5 * 2.0    # close + (1.5*tp_mult)*ATR = 104.5


# -- safe vs aggressive entry ------------------------------------------------- #

def test_safe_and_aggressive_entries():
    lv = build_levels(side=1, close=100.0, atr=2.0)
    # Safe = favorable edge (limit, best price), aggressive = worst edge (chase).
    assert lv.entry_safe == lv.entry_low
    assert lv.entry_aggressive == lv.entry_high
    # Best-case R:R (from the safe entry) beats the conservative reported R:R.
    assert lv.rr_safe_tp1 > lv.rr_tp1


# -- minimum R:R floor -------------------------------------------------------- #

def test_min_rr_floor_flag():
    # Wide band + tiny TP => even best-case R:R-to-TP1 < 1.0 => floor fails.
    lv = build_levels(side=1, close=100.0, atr=2.0, sl_atr_mult=1.0, tp_atr_mult=0.2,
                      entry_band_atr=0.25, min_rr_floor=1.0)
    assert lv.min_rr_ok is False
    lv2 = build_levels(side=1, close=100.0, atr=2.0, sl_atr_mult=1.0, tp_atr_mult=2.0,
                       min_rr_floor=1.0)
    assert lv2.min_rr_ok is True


# -- structure-aware snapping ------------------------------------------------- #

def test_tp_snaps_inside_nearby_structural_target_long():
    """A confirmed swing high just beyond an ATR target pulls the TP to just inside
    it (bank profit before the obstacle) instead of overshooting into resistance."""
    # ATR tp2 = close + 2*ATR = 104.0. Put a swing high at 104.2 (within snap window).
    lv = build_levels(side=1, close=100.0, atr=2.0, sl_atr_mult=1.0, tp_atr_mult=2.0,
                      structural_targets=[104.2], snap_atr=0.5)
    assert lv.tp2 < 104.2                       # snapped to just inside the level
    assert abs(lv.tp2 - 104.2) <= 0.5 * 2.0
    # Ordering preserved after snapping.
    assert lv.tp1 < lv.tp2 < lv.tp3


def test_tp_pulls_back_before_resistance_inside_nominal_target_long():
    """Do not buy directly into nearby resistance: TP1 must sit before the obstacle,
    and the resulting R:R floor should be allowed to reject the trade."""
    lv = build_levels(side=1, close=100.0, atr=2.0, sl_atr_mult=1.0, tp_atr_mult=2.0,
                      structural_targets=[100.6], min_rr_floor=1.0)
    assert lv.tp1 < 100.6
    assert lv.rr_safe_tp1 < 1.0
    assert lv.min_rr_ok is False


def test_tp_pulls_back_before_support_inside_nominal_target_short():
    lv = build_levels(side=-1, close=100.0, atr=2.0, sl_atr_mult=1.0, tp_atr_mult=2.0,
                      structural_targets=[99.4], min_rr_floor=1.0)
    assert lv.tp1 > 99.4
    assert lv.rr_safe_tp1 < 1.0
    assert lv.min_rr_ok is False


def test_far_structural_target_is_ignored():
    lv = build_levels(side=1, close=100.0, atr=2.0, sl_atr_mult=1.0, tp_atr_mult=2.0,
                      structural_targets=[130.0], snap_atr=0.5)
    assert lv.tp2 == 104.0                       # untouched: target out of snap range


def test_structural_stop_tightens_sl_long():
    """A structural stop closer to entry than the ATR stop tightens the SL."""
    # ATR stop = 98.0. Structural stop (below a swing low) at 99.0 is tighter.
    lv = build_levels(side=1, close=100.0, atr=2.0, sl_atr_mult=1.0, tp_atr_mult=2.0,
                      structural_stop=99.0)
    assert lv.sl == 99.0
    # A looser structural stop is ignored (keep the tighter ATR stop).
    lv2 = build_levels(side=1, close=100.0, atr=2.0, sl_atr_mult=1.0, tp_atr_mult=2.0,
                       structural_stop=95.0)
    assert lv2.sl == 98.0
