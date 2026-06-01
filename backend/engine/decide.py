"""Decision engine: produce a single, causal, no-repaint Signal for the latest bar.

It evaluates the primary rule at the most-recent CLOSED bar, asks the calibrated
meta-model for the confidence, builds levels, applies gating, and emits a Signal
anchored to that bar (with a no-repaint hash). Output is a fully-specified setup or
NO_TRADE — never a silent mutation of a past signal.
"""

from __future__ import annotations

import pandas as pd

from backend.features.build import build_features
from backend.labeling.primary import primary_side_live
from backend.utils.indicators import atr

from .factors import factor_breakdown, market_safety
from .gating import GateConfig, gate
from .honest import breakeven_win_rate, expected_r, session_of
from .levels import build_levels
from .models import RiskReward, Signal, Zone, no_repaint_hash

# Regime -> primary-rule switch (used when primary_kind="auto"). Trend-follow in a
# trend, mean-revert/sweep in a range; high-vol/news stands down entirely.
_REGIME_PRIMARY = {0: "sweep", 1: "trend", 2: "stand_down"}


def select_primary_kind(regime_code: int, default: str = "breakout") -> str:
    """Pick the primary rule for the current regime (or ``default`` if unmapped)."""
    return _REGIME_PRIMARY.get(regime_code, default)

_REGIME_NAME = {0: "ranging", 1: "trending", 2: "high_vol_news"}
_SESSION_REASON = {
    "session_asia": "asia_session", "session_london": "london_session",
    "session_newyork": "newyork_session", "session_overlap": "overlap_session",
}
_TF_MIN = {"1m": 1, "5m": 5, "15m": 15, "30m": 30, "1h": 60, "4h": 240, "1d": 1440}

# Distances beyond this many ATRs are the "no level active" sentinel (see build.py).
_DIST_SENTINEL = 49.0


def _finite_dist(row: pd.Series, col: str) -> float | None:
    d = float(row.get(col, _DIST_SENTINEL))
    if not (d == d) or abs(d) >= _DIST_SENTINEL:
        return None
    return d


def _structural_levels(row: pd.Series, close: float, atr: float, side: int):
    """Read structural TP magnets + a candidate stop from the causal feature row.

    Distances are stored in ATR units (struct_/liq_ columns). Only finite, non-
    sentinel values become real prices; build_levels filters by the snap window, so
    far levels are harmless. Reads bar-t values only — no look-ahead.
    """
    def _price(dist_col: str, sign: int) -> float | None:
        d = float(row.get(dist_col, _DIST_SENTINEL))
        if not (d == d) or abs(d) >= _DIST_SENTINEL:  # NaN or sentinel
            return None
        return close + sign * d * atr

    targets: list[float] = []
    stop: float | None = None
    if side > 0:
        for col in ("struct_dist_swing_high", "liq_dist_prior_day_high"):
            p = _price(col, +1)
            if p is not None and p > close:
                targets.append(p)
        swing_low = _price("struct_dist_swing_low", -1)
        if swing_low is not None:
            stop = swing_low - 0.3 * atr     # wider structural buffer for 5m wick/noise
    else:
        for col in ("struct_dist_swing_low", "liq_dist_prior_day_low"):
            p = _price(col, -1)
            if p is not None and p < close:
                targets.append(p)
        swing_high = _price("struct_dist_swing_high", +1)
        if swing_high is not None:
            stop = swing_high + 0.3 * atr     # wider structural buffer for 5m wick/noise
    return targets, stop


def _location_rejections(row: pd.Series, side: int, stop_distance_atr: float, cfg: GateConfig) -> list[str]:
    """Reject chase entries: long must be near support, short must be near resistance.

    Uses only causal distance features from the decision bar. This is a trade-location
    filter, not a prediction: it blocks buying the upper extension or selling the lower
    extension where the next likely move is often mean reversion.
    """
    reasons: list[str] = []
    rsi = float(row.get("mom_rsi", 50.0) or 50.0)
    if side > 0:
        anchor = _finite_dist(row, "struct_dist_swing_low")
        if anchor is None or anchor > cfg.max_entry_from_anchor_atr or rsi > cfg.max_long_rsi:
            reasons.append("bad_trade_location")
    else:
        anchor = _finite_dist(row, "struct_dist_swing_high")
        if anchor is None or anchor > cfg.max_entry_from_anchor_atr or rsi < cfg.min_short_rsi:
            reasons.append("bad_trade_location")
    if stop_distance_atr < cfg.min_stop_atr:
        reasons.append("stop_too_tight")
    return reasons


def _context_reasons(row: pd.Series, side: int) -> list[str]:
    reasons: list[str] = []
    if row.get("liq_sweep_recent", 0) == 1:
        reasons.append("liquidity_sweep")
    if row.get("smc_in_fvg", 0) > 0:
        reasons.append("bullish_fvg")
    elif row.get("smc_in_fvg", 0) < 0:
        reasons.append("bearish_fvg")
    if row.get("smc_in_ob", 0) != 0:
        reasons.append("order_block")
    if row.get("struct_bos_dir", 0) > 0:
        reasons.append("bos_up")
    elif row.get("struct_bos_dir", 0) < 0:
        reasons.append("bos_down")
    if row.get("struct_choch", 0) == 1:
        reasons.append("choch")
    if row.get("regime_trend_dir", 0) == side and side != 0:
        reasons.append("htf_trend_aligned")
    for col, key in _SESSION_REASON.items():
        if row.get(col, 0) == 1:
            reasons.append(key)
    return reasons


def decide(
    bars: pd.DataFrame,
    bundle,
    symbol: str,
    *,
    timeframe: str,
    primary_kind: str = "breakout",
    gate_cfg: GateConfig | None = None,
    atr_lookback: int = 14,
    valid_bars: int = 3,
    entry_band_atr: float = 0.25,
    sl_atr_mult: float = 1.0,
    tp_atr_mult: float = 2.0,
) -> Signal:
    gate_cfg = gate_cfg or GateConfig()
    bars = bars.reset_index(drop=True)
    n = len(bars)
    di = n - 1  # most recent CLOSED bar
    feats = build_features(bars, atr_lookback=atr_lookback, timeframe=timeframe)
    a = atr(bars, atr_lookback).to_numpy(float)
    row = feats.iloc[di]
    t_close = pd.Timestamp(bars["time_utc"].iloc[di]).isoformat()
    regime_code = int(row.get("regime_code", 0))
    base = Signal(
        symbol=symbol, timeframe=timeframe, generated_at=t_close, direction="NO_TRADE",
        status="NO_TRADE",
        regime=_REGIME_NAME.get(regime_code, "ranging"),
        market_safety=market_safety(row),
        decision_bar=t_close, no_repaint_hash=no_repaint_hash(bars, di),
        valid_until=(pd.Timestamp(bars["time_utc"].iloc[di])
                     + pd.Timedelta(minutes=_TF_MIN.get(timeframe, 60) * valid_bars)).isoformat(),
    )

    # Regime -> strategy switch: in "auto" mode the primary rule follows the regime,
    # and the high-vol/news regime stands down entirely (capital preservation).
    eff_kind = select_primary_kind(regime_code) if primary_kind == "auto" else primary_kind
    if eff_kind == "stand_down":
        base.strategy = "stand_down"
        base.reason = ["high_vol_news"]
        return base
    base.strategy = eff_kind

    # Live primary evaluation at the just-closed bar (NOT the backtest generator,
    # which excludes recent bars). Returns +1/-1/0 from causal info only.
    side = primary_side_live(bars, feats, di, eff_kind)
    if side == 0:
        base.reason = ["no_setup"]
        return base
    base.factors = factor_breakdown(row, side)

    vol = a[di]
    if not (vol and vol == vol and vol > 0):  # NaN/0 guard
        base.reason = ["no_setup"]
        return base

    confidence = 0
    if bundle is not None:
        try:
            conf = float(bundle.predict_confidence(feats.iloc[[di]])[0])
            confidence = int(round(conf * 100))
        except Exception:
            confidence = 0

    close = float(bars["close"].iloc[di])
    targets, structural_stop = _structural_levels(row, close, vol, side)
    lv = build_levels(
        side=side, close=close, atr=vol,
        sl_atr_mult=sl_atr_mult, tp_atr_mult=tp_atr_mult, entry_band_atr=entry_band_atr,
        structural_targets=targets, structural_stop=structural_stop,
        min_rr_floor=gate_cfg.min_rr_tp1,
    )

    # Honest display metrics (display-only, causal): breakeven hurdle from the safe R:R,
    # model-implied E[R], and the active session. Set on BOTH branches (reject + actionable)
    # so a rejected setup still shows the user the geometry it would have required.
    base.session = session_of(row)
    base.breakeven_win_rate = breakeven_win_rate(lv.rr_safe_tp1)
    base.expected_r = expected_r(confidence, lv.rr_safe_tp1)

    reasons = _context_reasons(row, side)
    stop_distance_atr = abs(lv.entry_safe - lv.sl) / vol
    rejects = gate(
        # Min-R:R floor on the BEST-CASE reward:risk to TP1 (safe entry): if even the
        # favorable fill cannot clear 1R, the setup's geometry is rejected outright.
        confidence=confidence, rr_tp1=lv.rr_safe_tp1, regime_code=regime_code,
        # Real higher-timeframe trend (Phase 2) drives the alignment gate.
        trend_dir=float(row.get("htf_trend_dir", 0)), side=side, cfg=gate_cfg,
        market_safety=base.market_safety,
    )
    rejects.extend(_location_rejections(row, side, stop_distance_atr, gate_cfg))

    if rejects:
        base.direction = "NO_TRADE"
        base.confidence = confidence
        base.reason = reasons + rejects
        return base

    base.direction = "LONG" if side > 0 else "SHORT"
    base.confidence = confidence
    base.entry_zone = Zone(low=round(lv.entry_low, 2), high=round(lv.entry_high, 2))
    base.entry_safe = round(lv.entry_safe, 2)
    base.entry_aggressive = round(lv.entry_aggressive, 2)
    base.sl = round(lv.sl, 2)
    base.tp1 = round(lv.tp1, 2)
    base.tp2 = round(lv.tp2, 2)
    base.tp3 = round(lv.tp3, 2)
    base.risk_reward = RiskReward(
        to_tp1=round(lv.rr_tp1, 2), to_tp2=round(lv.rr_tp2, 2),
        to_tp3=round(lv.rr_tp3, 2), to_tp1_safe=round(lv.rr_safe_tp1, 2),
    )
    base.reason = reasons
    base.status = "VALID"
    return base
