"""Factor-contribution breakdown + market-safety — UI TRANSPARENCY ONLY.

These numbers explain *which kinds of evidence* point the same way as the proposed
side; they are explicitly **NOT** the probability and never feed the gate. The
calibrated meta-model remains the sole confidence source. Everything here is read
from the causal feature row at the decision bar (no look-ahead).

``factor_breakdown`` returns, per engine group, an alignment score in 0..100 = the
share of that group's directional features that agree with the trade side. A flat /
neutral feature contributes nothing to either side. ``market_safety`` maps the
volatility regime to a stable key the frontend localizes (ar/en).
"""

from __future__ import annotations

import math

import pandas as pd

# Directional features per engine group: each yields +1/-1/0 agreement with side.
# Keys are stable; the frontend localizes group labels.
_GROUPS: dict[str, list[str]] = {
    "trend": ["trend_ema_cascade", "trend_supertrend_dir", "trend_hh_hl",
              "trend_ema_slope", "regime_trend_dir"],
    "momentum": ["mom_macd_hist", "mom_rsi_div", "mom_rsi", "mom_stoch_rsi"],
    "price_action": ["pa_pin_bar", "pa_engulfing", "pa_breakout_candle"],
    "smc": ["struct_bos_dir", "struct_choch", "smc_in_fvg", "smc_in_ob"],
    "liquidity": ["liq_sweep_dir", "liq_fake_breakout"],
    "mtf": ["htf_trend_dir", "htf_bos_dir"],
}

# Features whose RAW value is not a clean +/- sign need a directional reading.
_CENTERED = {"mom_rsi": 50.0, "mom_stoch_rsi": 0.5}  # >center => bullish bias


def _direction(col: str, value: float) -> int:
    """Map a feature value to a bullish(+1)/bearish(-1)/neutral(0) vote."""
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return 0
    if col in _CENTERED:
        c = _CENTERED[col]
        return 1 if value > c else (-1 if value < c else 0)
    if col == "struct_choch":  # change-of-character: a flag, not a direction -> skip
        return 0
    return 1 if value > 0 else (-1 if value < 0 else 0)


def factor_breakdown(row: pd.Series, side: int) -> dict[str, int]:
    """Per-group alignment score 0..100 with the proposed ``side`` (+1 long / -1 short).

    Transparency only — NOT a probability. A group with no active directional feature
    scores 0 (no evidence either way).
    """
    out: dict[str, int] = {}
    for group, cols in _GROUPS.items():
        votes = [_direction(c, float(row.get(c, 0.0))) for c in cols]
        active = [v for v in votes if v != 0]
        if not active:
            out[group] = 0
            continue
        agree = sum(1 for v in active if v == side)
        out[group] = int(round(100 * agree / len(active)))
    return out


def market_safety(row: pd.Series) -> str:
    """Stable safety key from the volatility regime (frontend localizes ar/en).

    ``danger``  -> high-vol / news regime (stand down).
    ``caution`` -> elevated ATR z-score or strong compression (regime in transition).
    ``safe``    -> normal conditions.
    """
    regime_code = int(row.get("regime_code", 0))
    if regime_code == 2:
        return "danger"
    atr_z = float(row.get("regime_atr_z", 0.0) or 0.0)
    vol_comp = float(row.get("regime_vol_compression", 1.0) or 1.0)
    if (atr_z == atr_z and atr_z >= 1.0) or (vol_comp == vol_comp and vol_comp >= 1.5):
        return "caution"
    return "safe"
