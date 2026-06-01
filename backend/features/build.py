"""Assemble the causal feature matrix from a canonical bars frame.

Every column is computed using bars <= t only (confirmation lags applied where
structure looks forward). The output is aligned 1:1 to ``bars`` (same index/length);
warmup rows contain NaN and are dropped by the model layer, never imputed globally.
The freeze test (tests/unit/test_features.py) recomputes on a truncated series and
asserts identical values on overlapping bars.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from backend.data.timeutils import tag_sessions
from backend.utils.indicators import atr

from .context import context_features
from .fractional_diff import frac_diff
from .fundamental import fundamental_features
from .liquidity import liquidity_features
from .macro import macro_features
from .momentum import momentum_features
from .mtf import mtf_features
from .price_action import price_action_features
from .regime import regime_features
from .registry import feature_columns
from .smc import smc_features
from .smc_extra import smc_extra_features
from .structure import structure_features
from .trend import trend_features
from .volatility import volatility_features
from .volume import volume_features
from .vwap import vwap_features

# Sentinels for "no zone/level currently active" (informative missingness, in ATR units).
DIST_CAP = 50.0
BARS_CAP = 9999.0
_DIST_COLS = [
    "struct_dist_swing_high", "struct_dist_swing_low",
    "smc_dist_bull_fvg", "smc_dist_bear_fvg", "smc_dist_bull_ob", "smc_dist_bear_ob",
    "liq_dist_prior_day_high", "liq_dist_prior_day_low",
]


def build_features(
    bars: pd.DataFrame,
    *,
    atr_lookback: int = 14,
    swing_left: int = 3,
    swing_right: int = 3,
    fd_order: float = 0.4,
    sessions_utc: dict | None = None,
    timeframe: str | None = None,
) -> pd.DataFrame:
    """Return the feature matrix aligned to ``bars`` (causal)."""
    bars = bars.reset_index(drop=True)
    a = atr(bars, atr_lookback)

    parts = [
        pd.DataFrame({"fd_logclose": frac_diff(np.log(bars["close"]), d=fd_order)}, index=bars.index),
        regime_features(bars, atr_lookback=atr_lookback),
        structure_features(bars, a, left=swing_left, right=swing_right),
        liquidity_features(bars, a, left=swing_left, right=swing_right),
        smc_features(bars, a),
        volume_features(bars),
        # Phase 1 fusion features (causal; each pending OOS ablation in Phase 5).
        trend_features(bars, a, swing_left=swing_left, swing_right=swing_right),
        momentum_features(bars, a, swing_left=swing_left, swing_right=swing_right),
        volatility_features(bars),
        price_action_features(bars, a),
        smc_extra_features(bars, a, left=swing_left, right=swing_right),
        # Phase 2 true multi-timeframe confirmation (right-closed HTF, causal merge).
        mtf_features(bars, timeframe=timeframe, swing_left=swing_left, swing_right=swing_right),
        # Round-4 context hypotheses (cyclical clock, range position, round-number, HTF RSI).
        context_features(bars, a, timeframe=timeframe, atr_lookback=atr_lookback),
        # VWAP family (daily-anchored, causal).
        vwap_features(bars, a),
        # Macro / economic-calendar (causal; neutral sentinels until a calendar is ingested).
        macro_features(bars),
        # Fundamental gold drivers from FRED (real yield, dollar) — causal, release-lagged.
        fundamental_features(bars),
    ]
    feats = pd.concat(parts, axis=1)

    # Session flags (causal: each bar's own UTC time).
    sessions = sessions_utc or {
        "asia": {"start": "23:00", "end": "07:00"},
        "london": {"start": "07:00", "end": "16:00"},
        "newyork": {"start": "12:00", "end": "21:00"},
        "overlap": {"start": "12:00", "end": "16:00"},
    }
    tagged = tag_sessions(bars[["time_utc"]], sessions)
    for name in sessions:
        feats[f"session_{name}"] = tagged[f"session_{name}"].astype(float).values

    # Informative missingness: "no zone/level currently" -> a far sentinel, not warmup.
    # (A NaN here means 'none active', distinct from rolling-window warmup NaN.)
    feats[_DIST_COLS] = feats[_DIST_COLS].fillna(DIST_CAP)
    feats["struct_bars_since_bos"] = feats["struct_bars_since_bos"].fillna(BARS_CAP)

    # Carry time + close for downstream alignment/labeling (not model features).
    feats.insert(0, "time_utc", bars["time_utc"].values)
    feats["close"] = bars["close"].values
    return feats


def feature_matrix(feats: pd.DataFrame) -> tuple[pd.DataFrame, pd.Index]:
    """Return (X over registered feature columns, index of rows with no NaN)."""
    cols = feature_columns()
    X = feats[cols]
    valid = X.dropna().index
    return X, valid
