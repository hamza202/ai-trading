"""Round-4 hypothesis features — context the existing 54 do not capture.

Each is a falsifiable hypothesis on trial (feature-contract), causal by construction, and
freeze-tested in tests/unit/test_context_features.py. Status starts ``pending``; the
research-loop ablation/search decides keep vs drop on OOS evidence.

All values at bar ``t`` use only bar ``t``'s own timestamp/price and trailing windows —
no future bars, no whole-series statistics. The HTF feature uses the same right-closed
resample + backward as-of merge as ``mtf.py`` (an HTF bar is invisible until it closes).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from backend.utils.indicators import atr

# Primary higher timeframe in minutes per LTF label (mirrors mtf.py).
_HTF_MINUTES: dict[str, int] = {
    "1m": 5, "5m": 15, "15m": 60, "30m": 60, "1h": 240, "4h": 1440, "1d": 1440,
}

_CTX_COLS = ["ctx_tod_sin", "ctx_tod_cos", "ctx_dow_sin", "ctx_dow_cos",
             "ctx_range_pos", "ctx_dist_round_atr", "ctx_htf_rsi"]


def _rsi(close: pd.Series, period: int = 14) -> pd.Series:
    """Wilder RSI in [0,100], trailing only (EMA of gains/losses). Causal."""
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)
    avg_gain = gain.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()
    avg_loss = loss.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    return 100.0 - 100.0 / (1.0 + rs)


def context_features(
    bars: pd.DataFrame,
    a: pd.Series | None = None,
    *,
    timeframe: str | None = None,
    range_lookback: int = 20,
    round_step: float = 10.0,
    atr_lookback: int = 14,
    rsi_period: int = 14,
) -> pd.DataFrame:
    """Return Round-4 context features aligned 1:1 to ``bars`` (causal).

    Feature contract
    ----------------
    ctx_tod_sin / ctx_tod_cos
        Definition: sin/cos(2π · (hour + minute/60) / 24) from the bar's own UTC time.
        Lookback: 0. Causal lag = 0. Hypothesis: gold has strong intraday seasonality
        (session opens, fixings); a cyclical clock lets the model condition on time-of-day
        without a discontinuity at midnight.
    ctx_dow_sin / ctx_dow_cos
        Definition: sin/cos(2π · dayofweek / 7), dayofweek in [0=Mon .. 6=Sun].
        Lookback: 0. Causal lag = 0. Hypothesis: weekday effects (Monday gaps, Friday
        position-squaring) change setup quality.
    ctx_range_pos
        Definition: (close - min(low, range_lookback)) / (max(high, range_lookback) -
        min(low, range_lookback)) over the trailing window INCLUDING bar t, in [0,1].
        Lookback: range_lookback (20). Causal lag = 0. Hypothesis: where price sits inside
        its recent range separates breakout (near extremes) from mean-reversion (mid-range).
    ctx_dist_round_atr
        Definition: |close - nearest multiple of round_step| / ATR(atr_lookback).
        round_step default $10. Lookback: atr_lookback. Causal lag = 0. Hypothesis: gold
        respects round-number levels; proximity (in volatility units) conditions reactions.
    ctx_htf_rsi
        Definition: Wilder RSI(rsi_period) on the last CLOSED higher-timeframe close,
        right-closed resample + backward as-of merge (HTF per _HTF_MINUTES). Lookback:
        rsi_period HTF bars. Causal lag = 0 (only closed HTF bars). Hypothesis: HTF
        momentum (not just direction) conditions whether an LTF setup continues.
    """
    n = len(bars)
    out = pd.DataFrame(index=bars.index)
    t = pd.to_datetime(bars["time_utc"], utc=True).reset_index(drop=True)

    # --- cyclical clock (bar's own timestamp) ----------------------------- #
    hour_frac = t.dt.hour.to_numpy(float) + t.dt.minute.to_numpy(float) / 60.0
    out["ctx_tod_sin"] = np.sin(2 * np.pi * hour_frac / 24.0)
    out["ctx_tod_cos"] = np.cos(2 * np.pi * hour_frac / 24.0)
    dow = t.dt.dayofweek.to_numpy(float)
    out["ctx_dow_sin"] = np.sin(2 * np.pi * dow / 7.0)
    out["ctx_dow_cos"] = np.cos(2 * np.pi * dow / 7.0)

    # --- range position (trailing, includes current bar) ------------------ #
    hi = bars["high"].astype(float).rolling(range_lookback, min_periods=range_lookback).max()
    lo = bars["low"].astype(float).rolling(range_lookback, min_periods=range_lookback).min()
    span = (hi - lo).where((hi - lo) > 0, np.nan)
    out["ctx_range_pos"] = ((bars["close"].astype(float) - lo) / span).to_numpy(float)

    # --- distance to nearest round number, in ATR units ------------------- #
    av = (a if a is not None else atr(bars, atr_lookback)).to_numpy(float)
    close = bars["close"].to_numpy(float)
    nearest = np.round(close / round_step) * round_step
    safe_atr = np.where(np.isfinite(av) & (av > 0), av, np.nan)
    out["ctx_dist_round_atr"] = np.abs(close - nearest) / safe_atr

    # --- HTF RSI (right-closed resample + backward as-of merge) ----------- #
    out["ctx_htf_rsi"] = _htf_rsi(bars, t, timeframe, rsi_period)
    return out[_CTX_COLS]


def _htf_rsi(bars: pd.DataFrame, t: pd.Series, timeframe: str | None, period: int) -> np.ndarray:
    n = len(bars)
    htf_min = _HTF_MINUTES.get(timeframe) if timeframe in _HTF_MINUTES else None
    if htf_min is None:
        if len(t) >= 3:
            step = t.diff().dt.total_seconds().median() / 60.0
            htf_min = int(max(1, round(step)) * 4) if np.isfinite(step) and step > 0 else 240
        else:
            htf_min = 240
    idx = pd.DatetimeIndex(t)
    idx.name = "time_utc"
    h = pd.DataFrame({"close": bars["close"].to_numpy(float)}, index=idx)
    htf = (h.resample(f"{htf_min}min", closed="right", label="right")
           .agg({"close": "last"}).dropna().reset_index())
    if len(htf) < period + 2:
        return np.full(n, np.nan)
    htf["ctx_htf_rsi"] = _rsi(htf["close"], period).to_numpy(float)
    merged = pd.merge_asof(pd.DataFrame({"time_utc": t}), htf[["time_utc", "ctx_htf_rsi"]],
                           on="time_utc", direction="backward", allow_exact_matches=True)
    return merged["ctx_htf_rsi"].to_numpy(float)
