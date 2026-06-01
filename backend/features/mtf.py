"""True multi-timeframe (MTF) confirmation features — right-closed, no look-ahead.

For a decision bar on the lower timeframe (LTF), we attach the trend/structure of
the **last fully-closed** higher-timeframe (HTF) bar. Causality is enforced two ways:

1. **Right-closed / right-labeled resampling.** An HTF bar covering ``(L-step, L]``
   is labeled at its CLOSE time ``L`` and is computed only from LTF bars in that
   window (all ``<= L``).
2. **Backward as-of merge.** Each LTF bar at time ``τ`` is matched to the most recent
   HTF bar with label ``<= τ`` — i.e. an HTF bar that has already CLOSED by ``τ``. An
   HTF bar still forming (label ``> τ``) is invisible until it closes.

Appending future LTF bars can only complete *future* HTF windows, never alter the
HTF bar a past LTF bar already mapped to — so the freeze test passes (no repaint).

HTF map (primary next-higher TF): 1m->5m, 5m->15m, 15m->1h, 30m->1h, 1h->4h, 4h->1d.
When the timeframe is unknown, the HTF step is inferred as 4x the LTF bar spacing.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from backend.data.timeutils import TIMEFRAME_MINUTES
from backend.utils.indicators import atr

from .structure import structure_features

# Primary higher timeframe, in minutes, per LTF label.
_HTF_MINUTES: dict[str, int] = {
    "1m": 5, "5m": 15, "15m": 60, "30m": 60, "1h": 240, "4h": 1440, "1d": 1440,
}

_MTF_COLS = ["htf_trend_dir", "htf_bos_dir"]


def _htf_minutes(timeframe: str | None, times: pd.Series) -> int:
    """Resolve the HTF step in minutes from the timeframe label, or infer 4x spacing."""
    if timeframe in _HTF_MINUTES:
        return _HTF_MINUTES[timeframe]
    # Infer LTF spacing from the median delta, then go one "tier" up (4x).
    if len(times) >= 3:
        step = pd.Series(times).diff().dt.total_seconds().median() / 60.0
        if np.isfinite(step) and step > 0:
            return int(max(1, round(step)) * 4)
    return TIMEFRAME_MINUTES["1h"] * 4


def mtf_features(
    bars: pd.DataFrame,
    *,
    timeframe: str | None = None,
    ema_fast: int = 20,
    ema_slow: int = 50,
    atr_lookback: int = 14,
    swing_left: int = 3,
    swing_right: int = 3,
) -> pd.DataFrame:
    """Return ``htf_trend_dir`` and ``htf_bos_dir`` aligned 1:1 to ``bars`` (causal).

    Feature contract
    ----------------
    htf_trend_dir : {-1, 0, +1}
        Sign of (EMA_fast - EMA_slow) on the HTF close, from the last CLOSED HTF bar.
        Causal (backward as-of merge); the HTF EMAs are trailing. Hypothesis: trading
        with the higher-timeframe trend raises trade quality.
    htf_bos_dir : {-1, 0, +1}
        HTF break-of-structure direction (``struct_bos_dir`` on the resampled HTF
        frame), from the last CLOSED HTF bar. Confirmation-lagged by ``swing_right``
        HTF bars. Hypothesis: an HTF structural break biases LTF continuation.
    """
    n = len(bars)
    zeros = pd.DataFrame({c: np.zeros(n) for c in _MTF_COLS}, index=bars.index)

    t = pd.to_datetime(bars["time_utc"], utc=True).reset_index(drop=True)
    t.name = "time_utc"
    htf_min = _htf_minutes(timeframe, t)
    rule = f"{htf_min}min"

    idx = pd.DatetimeIndex(t)  # tz-aware; keep tz through resample + merge
    idx.name = "time_utc"
    h = pd.DataFrame(
        {
            "open": bars["open"].to_numpy(float),
            "high": bars["high"].to_numpy(float),
            "low": bars["low"].to_numpy(float),
            "close": bars["close"].to_numpy(float),
        },
        index=idx,
    )
    htf = (
        h.resample(rule, closed="right", label="right")
        .agg({"open": "first", "high": "max", "low": "min", "close": "last"})
        .dropna()
        .reset_index()
    )
    # Need enough HTF history for EMAs + a confirmed swing; else leave as 0 (neutral).
    if len(htf) < max(ema_slow, swing_left + swing_right + 2) + 1:
        return zeros

    efast = htf["close"].ewm(span=ema_fast, adjust=False).mean()
    eslow = htf["close"].ewm(span=ema_slow, adjust=False).mean()
    trend_dir = np.sign((efast - eslow).to_numpy(float))

    a_htf = atr(htf, atr_lookback)
    bos_dir = structure_features(htf, a_htf, left=swing_left, right=swing_right)[
        "struct_bos_dir"
    ].to_numpy(float)

    htf_feat = pd.DataFrame(
        {"time_utc": htf["time_utc"], "htf_trend_dir": trend_dir, "htf_bos_dir": bos_dir}
    )

    # Backward as-of merge: LTF bar τ -> most recent HTF bar with CLOSE label <= τ.
    left = pd.DataFrame({"time_utc": t})  # tz-aware, already time-ascending
    merged = pd.merge_asof(
        left, htf_feat, on="time_utc", direction="backward", allow_exact_matches=True
    )
    return pd.DataFrame(
        {
            "htf_trend_dir": np.nan_to_num(merged["htf_trend_dir"].to_numpy(float)),
            "htf_bos_dir": np.nan_to_num(merged["htf_bos_dir"].to_numpy(float)),
        },
        index=bars.index,
    )
