"""Triple-barrier labeling (volatility-scaled), López de Prado style.

Causality contract (see the `leakage-audit` skill):
  * The volatility estimate and barrier levels for an event are fixed using
    information available at the ENTRY bar's close (trailing ATR only).
  * The forward scan that resolves the outcome is the *one* permitted look-ahead
    — that is a label's job. Its result is stamped at ``t_touch`` / ``confirmed_at``
    (the bar where the barrier was actually hit), NEVER back-dated to the entry bar.
  * Label columns must never be fed to a model as features, and the bars they
    consume must be purged/embargoed during cross-validation.

Outcome encoding:
  outcome   = "tp" | "sl" | "vertical"   (which barrier was touched first)
  label     = +1 (tp) | -1 (sl) | 0 (vertical/neutral)   primary label
  meta_label= 1 if the directional bet won (tp first) else 0   (for meta-labeling)
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from backend.utils.indicators import atr  # trailing ATR (causal)


@dataclass
class BarrierConfig:
    tp_atr_mult: float = 2.0
    sl_atr_mult: float = 1.0
    max_hold_bars: int = 24
    intrabar: str = "sl_first"  # conservative: adverse barrier wins on a tie within a bar


def first_touch(
    high: np.ndarray,
    low: np.ndarray,
    start: int,
    end: int,
    side: int,
    tp: float,
    sl: float,
    intrabar: str,
) -> tuple[int, str, float, bool] | None:
    """Scan bars [start, end] for the first barrier touch.

    Returns ``(idx, kind, price, straddle)`` or ``None`` if neither barrier is
    touched in range (``end`` inclusive). ``straddle`` is True when the resolving
    bar touched BOTH barriers — an ambiguous fill that OHLC data cannot resolve
    without ticks. The ``intrabar`` rule then decides ("sl_first" = conservative,
    assume the adverse barrier; "tp_first" = optimistic). Shared by the labeler
    and the backtester so both resolve fills identically.
    """
    for i in range(start, end + 1):
        if side > 0:
            tp_hit = high[i] >= tp
            sl_hit = low[i] <= sl
        else:
            tp_hit = low[i] <= tp
            sl_hit = high[i] >= sl
        if tp_hit and sl_hit:
            if intrabar == "tp_first":
                return i, "tp", tp, True
            return i, "sl", sl, True
        if tp_hit:
            return i, "tp", tp, False
        if sl_hit:
            return i, "sl", sl, False
    return None


def structure_levels(
    bars: pd.DataFrame,
    entry_idx: np.ndarray,
    sides: np.ndarray,
    atr_series: pd.Series,
    *,
    swing_lookback: int = 20,
    buffer_atr: float = 0.3,
    rr: float = 2.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Per-event DYNAMIC stop/target from market structure (causal).

    Stop sits just beyond the recent swing (the trade's invalidation): for a long, the
    lowest low of the trailing ``swing_lookback`` bars (INCLUDING the entry bar) minus a
    ``buffer_atr`` ATR cushion; target is ``rr`` times that risk. This is the "SL behind
    the order block / swept low" the strategies call for — it moves with structure and
    volatility per trade, unlike a fixed ATR multiple. Uses only bars <= entry (causal).
    Returns (tp_levels, sl_levels) aligned to ``entry_idx``; NaN where uncomputable.
    """
    high = bars["high"].to_numpy(float)
    low = bars["low"].to_numpy(float)
    close = bars["close"].to_numpy(float)
    a = atr_series.to_numpy(float)
    n = len(bars)
    tp_levels = np.full(len(entry_idx), np.nan)
    sl_levels = np.full(len(entry_idx), np.nan)
    for k in range(len(entry_idx)):
        ei, side = int(entry_idx[k]), int(sides[k])
        if ei < swing_lookback or ei >= n:
            continue
        vol = a[ei]
        if not np.isfinite(vol) or vol <= 0:
            continue
        entry = close[ei]
        buf = buffer_atr * vol
        if side > 0:
            sl = low[ei - swing_lookback:ei + 1].min() - buf  # recent swing low (causal)
            risk = entry - sl
            if risk <= 0:
                continue
            tp_levels[k], sl_levels[k] = entry + rr * risk, sl
        else:
            sl = high[ei - swing_lookback:ei + 1].max() + buf
            risk = sl - entry
            if risk <= 0:
                continue
            tp_levels[k], sl_levels[k] = entry - rr * risk, sl
    return tp_levels, sl_levels


def triple_barrier_labels(
    bars: pd.DataFrame,
    entry_idx: np.ndarray,
    sides: np.ndarray,
    cfg: BarrierConfig,
    *,
    atr_lookback: int = 14,
    atr_series: pd.Series | None = None,
    tp_levels: np.ndarray | None = None,
    sl_levels: np.ndarray | None = None,
) -> pd.DataFrame:
    """Label a set of events with the triple-barrier method.

    Parameters
    ----------
    bars : canonical OHLCV frame (UTC, validated), positionally indexed 0..n-1.
    entry_idx : integer positions into ``bars`` where each bet is opened (decision
                taken at that bar's close).
    sides : +1 (long) / -1 (short) per event.
    cfg : barrier configuration (ATR multiples, max hold, intrabar tie rule).
    atr_series : optional precomputed trailing ATR; computed if omitted.
    """
    n = len(bars)
    high = bars["high"].to_numpy(dtype=float)
    low = bars["low"].to_numpy(dtype=float)
    close = bars["close"].to_numpy(dtype=float)
    times = pd.to_datetime(bars["time_utc"], utc=True).to_numpy()

    a = (atr_series if atr_series is not None else atr(bars, atr_lookback)).to_numpy(dtype=float)

    rows = []
    for k in range(len(entry_idx)):
        ei = int(entry_idx[k])
        side = int(sides[k])
        if ei < 0 or ei >= n - 1:
            continue  # need at least one future bar to resolve
        vol = a[ei]
        if not np.isfinite(vol) or vol <= 0:
            continue  # ATR not available yet (warmup) -> skip event
        entry_price = close[ei]
        if tp_levels is not None and sl_levels is not None:
            # Per-event dynamic barriers (e.g. structure-based stop). Same levels are
            # used by the backtester, so labels and simulation stay consistent.
            tp, sl = tp_levels[k], sl_levels[k]
            if not (np.isfinite(tp) and np.isfinite(sl)):
                continue
        elif side > 0:
            tp = entry_price + cfg.tp_atr_mult * vol
            sl = entry_price - cfg.sl_atr_mult * vol
        else:
            tp = entry_price - cfg.tp_atr_mult * vol
            sl = entry_price + cfg.sl_atr_mult * vol

        scan_start = ei + 1
        scan_end = min(ei + cfg.max_hold_bars, n - 1)
        right_censored = (ei + cfg.max_hold_bars) > (n - 1)

        touch = first_touch(high, low, scan_start, scan_end, side, tp, sl, cfg.intrabar)
        if touch is not None:
            exit_idx, kind, exit_price, straddle = touch
            outcome = kind
        else:
            exit_idx = scan_end
            exit_price = close[exit_idx]
            outcome = "vertical"
            straddle = False

        risk = abs(entry_price - sl)
        ret = (exit_price / entry_price - 1.0) * side
        realized_r = ((exit_price - entry_price) * side) / risk if risk > 0 else np.nan
        label = {"tp": 1, "sl": -1, "vertical": 0}[outcome]

        rows.append(
            {
                "entry_idx": ei,
                "exit_idx": exit_idx,
                "t_entry": times[ei],
                "t_touch": times[exit_idx],
                "confirmed_at": times[exit_idx],  # outcome known only here
                "side": side,
                "entry_price": entry_price,
                "tp_level": tp,
                "sl_level": sl,
                "exit_price": exit_price,
                "outcome": outcome,
                "label": label,
                "meta_label": int(outcome == "tp"),
                "ret": ret,
                "realized_R": realized_r,
                "atr_at_entry": vol,
                "straddle": bool(straddle),
                "right_censored": bool(right_censored and outcome == "vertical"),
            }
        )

    out = pd.DataFrame(rows)
    if not out.empty:
        out["t_entry"] = pd.to_datetime(out["t_entry"], utc=True)
        out["t_touch"] = pd.to_datetime(out["t_touch"], utc=True)
        out["confirmed_at"] = pd.to_datetime(out["confirmed_at"], utc=True)
    return out
