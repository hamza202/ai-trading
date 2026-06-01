"""Signal schema, lifecycle, and the no-repaint hash.

The signal carries STABLE machine keys for direction/regime/reason (the frontend
localizes them to ar/en). ``no_repaint_hash`` is a digest of the exact input bars
used to produce the signal, so causality is auditable: the same bars must always
yield the same signal, and a signal can never be silently re-attributed.
"""

from __future__ import annotations

import hashlib

import pandas as pd
from pydantic import BaseModel, Field

# Stable reason keys (frontend maps to localized strings).
REASON_KEYS = {
    "liquidity_sweep", "bullish_fvg", "bearish_fvg", "order_block",
    "bos_up", "bos_down", "choch", "htf_trend_aligned",
    "asia_session", "london_session", "newyork_session", "overlap_session",
    "low_confidence", "rr_too_low", "no_setup", "high_vol_news", "htf_misaligned",
    "market_not_safe", "bad_trade_location", "stop_too_tight",
}


class Zone(BaseModel):
    low: float
    high: float


class RiskReward(BaseModel):
    # Conservative, anchored to the worst entry edge (what the badge shows).
    to_tp1: float
    to_tp2: float
    to_tp3: float = 0.0
    # Best case, anchored to the favorable (safe) entry — for transparency.
    to_tp1_safe: float = 0.0


class Signal(BaseModel):
    symbol: str
    timeframe: str
    generated_at: str               # ISO UTC of the decision bar's close
    direction: str                  # LONG | SHORT | NO_TRADE
    entry_zone: Zone | None = None
    entry_safe: float | None = None       # favorable edge: limit fill at the best price
    entry_aggressive: float | None = None # worst edge: chasing the move (R:R anchor)
    sl: float | None = None
    tp1: float | None = None
    tp2: float | None = None
    tp3: float | None = None
    risk_reward: RiskReward | None = None
    confidence: int = 0             # CALIBRATED probability, 0-100
    # Honest decision-support (display-only, never fed to the model): the win rate the R:R
    # ALONE requires to break even, the model-implied expected R, and the active session.
    # Shown together with the no-proven-edge disclaimer — never the confidence number alone.
    breakeven_win_rate: float | None = None  # 0-1, = 1/(1+rr_tp1_safe)
    expected_r: float | None = None          # model-implied E[R] per unit risk
    session: str = "none"                    # london | overlap | newyork | asia | none
    regime: str = "ranging"
    # Phase 3 transparency (NOT the probability): per-engine alignment 0-100 and a
    # stable market-safety key. The frontend localizes group labels + the key.
    factors: dict[str, int] = Field(default_factory=dict)
    market_safety: str = "safe"     # safe | caution | danger
    strategy: str = ""              # primary rule actually used (regime-selected)
    reason: list[str] = Field(default_factory=list)
    valid_until: str | None = None
    status: str = "VALID"           # VALID | INVALID | EXPIRED
    no_repaint_hash: str = ""
    decision_bar: str = ""          # ISO UTC of the bar this anchors to (immutable)


def no_repaint_hash(bars: pd.DataFrame, upto_idx: int) -> str:
    """SHA-256 of bars[0..upto_idx], proving exactly which data produced the signal.

    Includes every column the model consumes (OHLC + tick/real volume + time), so
    two inputs that differ in anything the features read produce different hashes.
    Causal: depends only on bars at/before the decision bar.
    """
    cols = [c for c in ["time_utc", "open", "high", "low", "close", "tick_volume", "real_volume"]
            if c in bars.columns]
    sub = bars.iloc[: upto_idx + 1][cols]
    payload = pd.util.hash_pandas_object(sub, index=False).values.tobytes()
    h = hashlib.sha256()
    h.update(payload)
    h.update(str(sub["time_utc"].iloc[-1]).encode())
    return h.hexdigest()[:32]
