"""Causal momentum features: RSI, ATR-normalized MACD histogram, StochRSI, and a
confirmation-lagged RSI divergence flag.

All per-bar features are trailing-only (Wilder/EMA smoothing, ``center=False``
rolling) so the value at bar ``t`` uses bars ``<= t`` exclusively. The divergence
flag is the only confirmation-lagged column: it relies on CONFIRMED swing points
(a swing at origin bar ``i`` needs ``swing_right`` future bars to be KNOWN), so it
is emitted only from the swing's ``confirm_idx`` onward — never attributed to the
origin bar. The freeze test guards no-repaint.

Feature contract
----------------
mom_rsi
    Definition : Wilder RSI(rsi_period). 100 - 100/(1+RS), RS = avg_gain/avg_loss,
                 with gains/losses smoothed by ewm(alpha=1/period, adjust=False).
    Range      : [0, 100].
    Lookback   : ~rsi_period (EWM warmup); first value at bar 0 is NaN (diff).
    Causal     : yes (no lag). Past-only diffs + EWM.
    Hypothesis : momentum extremes (overbought/oversold) carry information about
                 the quality of a setup.

mom_macd_hist
    Definition : (MACD - signal) / atr_t, where
                 MACD   = EMA(close, macd_fast) - EMA(close, macd_slow),
                 signal = EMA(MACD, macd_signal); EMAs via ewm(span, adjust=False).
                 Guard: atr_t <= 0 or NaN -> NaN.
    Range      : real (ATR-normalized; comparable across volatility regimes).
    Lookback   : ~macd_slow + macd_signal (EWM warmup).
    Causal     : yes (no lag).
    Hypothesis : sign/magnitude of MACD momentum, scaled by volatility, separates
                 trending from chop.

mom_stoch_rsi
    Definition : StochRSI(stoch_period) = (RSI - min(RSI, w)) / (max(RSI, w) - min(RSI, w))
                 over trailing window w = stoch_period (rolling, center=False,
                 min_periods=stoch_period). NaN where denominator == 0.
    Range      : [0, 1].
    Lookback   : rsi_period + stoch_period.
    Causal     : yes (no lag). RSI is causal; rolling min/max are trailing.
    Hypothesis : normalized position of RSI within its recent range flags
                 momentum exhaustion earlier than raw RSI.

mom_rsi_div
    Definition : RSI/price divergence flag in {-1, 0, +1}, using CONFIRMED swings.
                 +1 (bullish): last two confirmed swing LOWS show price making a
                    LOWER low while RSI (read at each swing's ORIGIN bar) makes a
                    HIGHER low.
                 -1 (bearish): last two confirmed swing HIGHS show price making a
                    HIGHER high while RSI makes a LOWER high.
                 0 otherwise.
    Range      : {-1, 0, +1}.
    Confirm lag: swing_right bars. The flag is emitted from the later swing's
                 ``confirm_idx`` (= origin + swing_right) onward and held until the
                 next confirmed swing of the same side updates it. RSI is read at
                 the swing ORIGIN bar, whose value is already known by confirm time.
    Causal     : yes, given the confirmation lag (no future bars used at emit time).
    Hypothesis : momentum/price divergence at structural swings precedes reversals.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from backend.features.structure import find_confirmed_swings


def _wilder_rsi(close: pd.Series, period: int) -> pd.Series:
    """Wilder RSI via ewm(alpha=1/period, adjust=False) on gains/losses (causal)."""
    delta = close.diff()  # past-only
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)
    avg_gain = gain.ewm(alpha=1.0 / period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1.0 / period, adjust=False).mean()
    rs = avg_gain / avg_loss
    rsi = 100.0 - 100.0 / (1.0 + rs)
    # avg_loss == 0 -> rs == inf -> rsi == 100 (all-gains); keep as 100.
    rsi = rsi.where(avg_loss != 0.0, 100.0)
    # bar 0 has NaN delta -> NaN smoothed values; mark NaN.
    rsi[delta.isna()] = np.nan
    return rsi


def momentum_features(
    bars: pd.DataFrame,
    atr_series: pd.Series,
    *,
    rsi_period: int = 14,
    macd_fast: int = 12,
    macd_slow: int = 26,
    macd_signal: int = 9,
    stoch_period: int = 14,
    swing_left: int = 3,
    swing_right: int = 3,
) -> pd.DataFrame:
    """Per-bar momentum features (causal; mom_rsi_div is confirmation-lagged)."""
    close = bars["close"].astype(float)
    high = bars["high"].to_numpy(float)
    low = bars["low"].to_numpy(float)
    a = atr_series.to_numpy(float)
    n = len(bars)

    # --- mom_rsi: Wilder RSI ---------------------------------------------------
    rsi = _wilder_rsi(close, rsi_period)
    rsi_arr = rsi.to_numpy(float)

    # --- mom_macd_hist: ATR-normalized MACD histogram --------------------------
    efast = close.ewm(span=macd_fast, adjust=False).mean()
    eslow = close.ewm(span=macd_slow, adjust=False).mean()
    macd = efast - eslow
    signal = macd.ewm(span=macd_signal, adjust=False).mean()
    hist = (macd - signal).to_numpy(float)
    safe_a = np.where((a > 0) & np.isfinite(a), a, np.nan)
    macd_hist = hist / safe_a

    # --- mom_stoch_rsi: normalized RSI position in its recent range ------------
    rsi_min = rsi.rolling(window=stoch_period, min_periods=stoch_period, center=False).min()
    rsi_max = rsi.rolling(window=stoch_period, min_periods=stoch_period, center=False).max()
    denom = (rsi_max - rsi_min).to_numpy(float)
    safe_denom = np.where((denom == 0.0) | ~np.isfinite(denom), np.nan, denom)
    stoch_rsi = (rsi.to_numpy(float) - rsi_min.to_numpy(float)) / safe_denom

    # --- mom_rsi_div: confirmation-lagged RSI divergence flag ------------------
    sh, sl = find_confirmed_swings(high, low, swing_left, swing_right)
    div = np.zeros(n)

    # Bullish: confirmed swing LOWS, price lower-low + RSI higher-low.
    # Bearish: confirmed swing HIGHS, price higher-high + RSI lower-high.
    # Emit each comparison's signal from the later swing's confirm_idx onward,
    # held until the next same-side confirmed swing produces a new comparison.
    events: list[tuple[int, float]] = []  # (confirm_idx, value)

    sl_sorted = sorted(sl, key=lambda s: s[1])  # by confirm idx
    for prev, cur in zip(sl_sorted, sl_sorted[1:], strict=False):
        prev_origin, _, prev_price = prev
        cur_origin, cur_confirm, cur_price = cur
        prev_rsi = rsi_arr[prev_origin]
        cur_rsi = rsi_arr[cur_origin]
        if not (np.isfinite(prev_rsi) and np.isfinite(cur_rsi)):
            continue
        val = 1.0 if (cur_price < prev_price and cur_rsi > prev_rsi) else 0.0
        events.append((cur_confirm, val))

    sh_sorted = sorted(sh, key=lambda s: s[1])
    for prev, cur in zip(sh_sorted, sh_sorted[1:], strict=False):
        prev_origin, _, prev_price = prev
        cur_origin, cur_confirm, cur_price = cur
        prev_rsi = rsi_arr[prev_origin]
        cur_rsi = rsi_arr[cur_origin]
        if not (np.isfinite(prev_rsi) and np.isfinite(cur_rsi)):
            continue
        val = -1.0 if (cur_price > prev_price and cur_rsi < prev_rsi) else 0.0
        events.append((cur_confirm, val))

    # Step the most-recent event forward (held until superseded).
    events.sort(key=lambda e: e[0])
    j = 0
    cur_val = 0.0
    for t in range(n):
        while j < len(events) and events[j][0] <= t:
            cur_val = events[j][1]
            j += 1
        div[t] = cur_val

    return pd.DataFrame(
        {
            "mom_rsi": rsi_arr,
            "mom_macd_hist": macd_hist,
            "mom_stoch_rsi": stoch_rsi,
            "mom_rsi_div": div,
        },
        index=bars.index,
    )
