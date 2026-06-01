"""Extra SMC features: equal-highs/lows liquidity pools and failed-breakout grabs.

All three columns are strictly causal — the value at bar ``t`` uses ONLY data at
``t``'s close or earlier. Swing structure is sourced from
:func:`find_confirmed_swings` / :func:`_step_last_confirmed`, which expose only
swings whose confirmation bar ``confirm_idx <= t`` (a ``right``-bar lag). The
freeze test in ``tests/unit/test_smc_extra.py`` is the no-repaint guard.

NOTE ON FOLLOW-THROUGH (deliberate causal choice): a textbook "fake breakout"
is usually defined as a wick beyond a level followed by NO continuation in the
NEXT bars. That definition needs FUTURE bars and is therefore non-causal /
repainting — it is FORBIDDEN here. Instead ``liq_fake_breakout`` is defined using
only information present at bar ``t``: a wick beyond a PRIOR-confirmed swing
level, a close back inside that level, and non-supportive (below trailing-average)
tick volume at bar ``t``. We intentionally EXCLUDE forward follow-through
confirmation to remain causal; the trade-off is more false positives than a
hindsight definition would show, which is the honest, no-look-ahead behaviour.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .structure import _step_last_confirmed, find_confirmed_swings


def smc_extra_features(
    bars: pd.DataFrame,
    atr_series: pd.Series,
    *,
    left: int = 3,
    right: int = 3,
    eq_tol_atr: float = 0.1,
    eq_lookback: int = 50,
    vol_lookback: int = 20,
) -> pd.DataFrame:
    """Equal-highs/lows pools and causal failed-breakout grabs.

    Returns a DataFrame indexed by ``bars.index`` with exactly three columns:

    ``smc_equal_highs`` (int {0, 1})
        Definition: 1 if, among the swing highs CONFIRMED as of bar ``t``, the
        two most-recent (by confirm order) sit within ``eq_tol_atr * atr_t`` of
        each other — an equal-highs liquidity pool resting above price. Else 0.
        Thresholds: ``eq_tol_atr`` (default 0.1 ATR). Only swings with
        ``confirm_idx <= t`` are considered (the ``eq_lookback`` bound caps how
        far back the pair may originate). Lookback: ``eq_lookback`` bars of swing
        history. Causal / confirmation lag = ``right`` (the swing-confirm delay).
        Hypothesis: clustered equal highs mark engineered liquidity that price
        tends to sweep, so their presence above flags a draw-on-liquidity target.

    ``smc_equal_lows`` (int {0, 1})
        Mirror of ``smc_equal_highs`` for confirmed swing lows — an equal-lows
        pool resting below price. Same thresholds, lookback, and lag = ``right``.
        Hypothesis: clustered equal lows mark sell-side liquidity drawing price
        down toward a sweep.

    ``liq_fake_breakout`` (int {-1, 0, +1})
        Definition AT BAR ``t`` ONLY (no future bars):
          * +1 (bullish / failed breakdown, sell-side grab):
            ``low_t < last_confirmed_swing_low`` AND ``close_t > that level``
            AND ``tick_volume_t < trailing mean`` over the prior ``vol_lookback``
            bars.
          * -1 (bearish / failed breakout, buy-side grab):
            ``high_t > last_confirmed_swing_high`` AND ``close_t < that level``
            AND ``tick_volume_t < trailing mean``.
          * 0 otherwise.
        Swing levels come from :func:`_step_last_confirmed` (lag-correct,
        ``confirm_idx <= t``). The trailing volume mean uses
        ``rolling(vol_lookback, min_periods=vol_lookback).shift(1)`` so it covers
        the PRIOR ``vol_lookback`` bars and excludes bar ``t`` itself. Lookback:
        ``vol_lookback`` bars + swing history. Causal / confirmation lag =
        ``right`` (via the confirmed swing). Forward follow-through is
        intentionally EXCLUDED (see module docstring) to stay causal.
        Hypothesis: a wick that pierces resting liquidity but closes back inside
        on weak volume is a grab-and-reject, implying continuation away from the
        swept side.
    """
    high = bars["high"].to_numpy(float)
    low = bars["low"].to_numpy(float)
    close = bars["close"].to_numpy(float)
    a = atr_series.to_numpy(float)
    n = len(bars)

    # Guard ATR: only finite, strictly-positive values are usable.
    safe_a = np.where((a > 0) & np.isfinite(a), a, np.nan)

    sh, sl = find_confirmed_swings(high, low, left, right)

    # --- Equal-highs / equal-lows pools (two most-recent confirmed swings) ---
    # Pre-sort by confirm idx; step a pointer so each bar t sees only swings
    # confirmed at or before t, then compare the two most recent.
    def _equal_flags(swings: list[tuple[int, int, float]]) -> np.ndarray:
        flags = np.zeros(n, dtype=int)
        swings_sorted = sorted(swings, key=lambda s: s[1])  # by confirm idx
        j = 0
        recent: list[tuple[int, int, float]] = []  # confirmed swings, in confirm order
        for t in range(n):
            while j < len(swings_sorted) and swings_sorted[j][1] <= t:
                recent.append(swings_sorted[j])
                j += 1
            if len(recent) >= 2:
                last = recent[-1]
                prev = recent[-2]
                # bound how far back the pairing may reach (origin bars)
                if (t - prev[0]) <= eq_lookback and np.isfinite(safe_a[t]):
                    if abs(last[2] - prev[2]) <= eq_tol_atr * safe_a[t]:
                        flags[t] = 1
        return flags

    equal_highs = _equal_flags(sh)
    equal_lows = _equal_flags(sl)

    # --- Causal failed-breakout (liquidity grab) ---
    sh_price, _ = _step_last_confirmed(n, sh)
    sl_price, _ = _step_last_confirmed(n, sl)

    vol = bars["tick_volume"].astype(float)
    trailing_vol = (
        vol.rolling(window=vol_lookback, min_periods=vol_lookback).mean().shift(1)
    ).to_numpy(float)

    fake = np.zeros(n, dtype=int)
    for t in range(n):
        v = trailing_vol[t]
        if not np.isfinite(v):
            continue
        low_vol = vol.iloc[t] < v
        if not low_vol:
            continue
        # bullish: wick below a confirmed swing low, close back above, weak vol
        if np.isfinite(sl_price[t]) and low[t] < sl_price[t] and close[t] > sl_price[t]:
            fake[t] = 1
        # bearish: wick above a confirmed swing high, close back below, weak vol
        elif np.isfinite(sh_price[t]) and high[t] > sh_price[t] and close[t] < sh_price[t]:
            fake[t] = -1

    return pd.DataFrame(
        {
            "smc_equal_highs": equal_highs,
            "smc_equal_lows": equal_lows,
            "liq_fake_breakout": fake,
        },
        index=bars.index,
    )
