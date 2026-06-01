"""Primary signal rules: propose a DIRECTION at certain bars (the 'when' + 'which way').

Meta-labeling then asks a secondary model 'should we take it?'. These rules are
deliberately simple and causal (they read only the causal feature frame and bar t).
The meta-model — not the rule — is the confidence gate.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from backend.baselines.atr_breakout import atr_breakout_signals
from backend.utils.indicators import (
    ha_atr_bands,
    ha_no_shadow,
    heikin_ashi,
    rolling_high,
    rolling_low,
)


def primary_side_live(
    bars: pd.DataFrame, feats: pd.DataFrame, di: int, kind: str = "breakout", **kw
) -> int:
    """Direction proposed by the primary rule AT bar ``di`` (the just-closed bar).

    Unlike ``primary_events`` (a backtest generator that needs future bars to
    resolve outcomes and therefore excludes the most recent bars), this evaluates
    only the causal ENTRY condition at ``di`` — required by the live decision
    engine. Returns +1 / -1 / 0. Reads only data at or before ``di``.
    """
    if di < 1 or di >= len(bars):
        return 0
    if kind == "breakout":
        lookback = kw.get("lookback", 20)
        hi = rolling_high(bars, lookback).to_numpy(float)  # prior-N high (shifted, causal)
        lo = rolling_low(bars, lookback).to_numpy(float)
        c = float(bars["close"].iloc[di])
        if np.isfinite(hi[di]) and c > hi[di]:
            return 1
        if np.isfinite(lo[di]) and c < lo[di]:
            return -1
        return 0
    if kind == "trend":
        tr = feats["regime_trend"].to_numpy(float)
        td = feats["regime_trend_dir"].to_numpy(float)
        thresh = kw.get("trend_thresh", 0.5)
        return int(td[di]) if (np.isfinite(tr[di]) and abs(tr[di]) >= thresh and td[di] != 0) else 0
    if kind == "bos":
        bos = feats["struct_bos_dir"].to_numpy(float)
        return int(bos[di]) if (bos[di] != 0 and bos[di] != bos[di - 1]) else 0
    if kind == "sweep":
        sd = feats["liq_sweep_dir"].to_numpy(float)
        return int(sd[di]) if sd[di] != 0 else 0
    if kind == "pullback":
        return _pullback_side(bars, feats, di)
    if kind == "rsi_revert":
        rsi = feats["mom_rsi"].to_numpy(float)
        lo, hi = kw.get("rsi_low", 30.0), kw.get("rsi_high", 70.0)
        if np.isfinite(rsi[di]) and np.isfinite(rsi[di - 1]):
            if rsi[di - 1] >= lo and rsi[di] < lo:
                return 1  # crossed into oversold -> mean-revert long
            if rsi[di - 1] <= hi and rsi[di] > hi:
                return -1
        return 0
    if kind == "thaal_ha_atr":
        return _thaal_ha_atr_side(bars, di, **kw)
    if kind == "synth":
        return _synth_side(bars, feats, di, **kw)
    if kind in ("confluence", "confluence_ha", "confluence_ha_pullback"):
        return _confluence_side(bars, feats, di, kind, **kw)
    raise ValueError(f"unknown primary kind {kind!r}")


def _confluence_side(bars: pd.DataFrame, feats: pd.DataFrame, di: int, kind: str, **kw) -> int:
    """Live evaluation of the confluence (and confluence_ha) rule at bar ``di`` (causal)."""
    if di < 1 or di >= len(bars):
        return 0
    thresh = kw.get("score_threshold", 0.85)
    vol_z_min = kw.get("vol_z_min", 1.0)

    def f(name: str) -> float:
        return float(feats[name].iloc[di]) if name in feats.columns else float("nan")

    bos, tdir = f("struct_bos_dir"), f("regime_trend_dir")
    side = int(bos) if bos != 0 else (int(np.sign(tdir)) if np.isfinite(tdir) else 0)
    if side == 0:
        return 0
    if kind in ("confluence_ha", "confluence_ha_pullback"):
        ha_dir = ha_no_shadow(bars, tolerance=kw.get("shadow_tol", 0.001))["ha_momentum_dir"].to_numpy(float)
        if ha_dir[di] != side:
            return 0
    casc, sweep, sweep_recent = f("trend_ema_cascade"), f("liq_sweep_dir"), f("liq_sweep_recent")
    in_fvg, volz = f("smc_in_fvg"), f("vol_tick_z")
    score = 0.0
    if (np.isfinite(casc) and np.sign(casc) == side) or (np.isfinite(tdir) and np.sign(tdir) == side):
        score += 0.25
    if sweep == side or (np.isfinite(sweep_recent) and sweep_recent > 0):
        score += 0.25
    if bos == side:
        score += 0.20
    if np.isfinite(in_fvg) and in_fvg != 0:
        score += 0.15
    if np.isfinite(volz) and volz >= vol_z_min:
        score += 0.15
    return side if score >= thresh else 0


def _synth_side(bars: pd.DataFrame, feats: pd.DataFrame, di: int, **kw) -> int:
    """Live evaluation of the synthesized strategy at bar ``di`` (causal). Mirrors the
    ``synth`` branch of ``primary_events``: London session, live volatility, TTM-squeeze
    release confirmed by WAE momentum. Returns +1 / -1 / 0."""
    if di < 41 or di >= len(bars):
        return 0
    close = bars["close"].astype(float)
    macd = close.ewm(span=20, adjust=False).mean() - close.ewm(span=40, adjust=False).mean()
    t1 = ((macd - macd.shift(1)) * kw.get("wae_sensitivity", 150.0)).to_numpy(float)
    mid = close.rolling(20, min_periods=20).mean()
    sd = close.rolling(20, min_periods=20).std()
    bb_u, bb_l = (mid + 2 * sd).to_numpy(), (mid - 2 * sd).to_numpy()
    tr = (bars["high"] - bars["low"]).rolling(20, min_periods=20).mean()
    kc_u, kc_l = (mid + 1.5 * tr).to_numpy(), (mid - 1.5 * tr).to_numpy()
    tt = pd.to_datetime(bars["time_utc"], utc=True)
    mod = int(tt.dt.hour.iloc[di] * 60 + tt.dt.minute.iloc[di])
    lon_s, lon_e = kw.get("lon_start", 420), kw.get("lon_end", 960)
    if not (lon_s <= mod < lon_e):
        return 0
    atrz = feats["regime_atr_z"].to_numpy(float) if "regime_atr_z" in feats else np.full(len(bars), np.nan)
    if not (np.isfinite(atrz[di]) and atrz[di] >= kw.get("z_min", 0.0)):
        return 0
    sqz_prev = bb_u[di - 1] < kc_u[di - 1] and bb_l[di - 1] > kc_l[di - 1]
    sqz_now = bb_u[di] < kc_u[di] and bb_l[di] > kc_l[di]
    expl = bb_u[di] - bb_l[di]
    if not (sqz_prev and not sqz_now and np.isfinite(t1[di]) and abs(t1[di]) > expl):
        return 0
    return 1 if t1[di] > 0 else -1


def _pullback_side(bars: pd.DataFrame, feats: pd.DataFrame, i: int) -> int:
    """Trend-continuation ENTRY AT VALUE (not at the extension): buy a pullback inside
    a higher-timeframe uptrend when a bullish reversal prints; mirror for shorts.

    This deliberately replaces breakout-chasing (which enters AFTER a large move) with
    a dip/rally entry, giving a tighter invalidation and better location. Fully causal:
    every value is read at bar ``i`` (or i-1) only.
    """
    if i < 1 or i >= len(bars):
        return 0
    htf = float(feats["htf_trend_dir"].iloc[i]) if "htf_trend_dir" in feats else 0.0
    rsi = float(feats["mom_rsi"].iloc[i]) if "mom_rsi" in feats else float("nan")
    pin = float(feats["pa_pin_bar"].iloc[i]) if "pa_pin_bar" in feats else 0.0
    eng = float(feats["pa_engulfing"].iloc[i]) if "pa_engulfing" in feats else 0.0
    if not (rsi == rsi):  # NaN guard (warmup)
        return 0
    c = bars["close"].to_numpy(float)
    o = bars["open"].to_numpy(float)
    bull_rev = pin > 0 or eng > 0 or (c[i] > o[i] and c[i - 1] < o[i - 1])
    bear_rev = pin < 0 or eng < 0 or (c[i] < o[i] and c[i - 1] > o[i - 1])
    # Uptrend + RSI pulled back into the 35-55 value band + bullish reversal -> long.
    if htf > 0 and 35.0 <= rsi <= 55.0 and bull_rev:
        return 1
    if htf < 0 and 45.0 <= rsi <= 65.0 and bear_rev:
        return -1
    return 0


def _thaal_ha_atr_side(
    bars: pd.DataFrame,
    i: int,
    *,
    atr_period: int = 10,
    multiplier: float = 3.0,
    shadow_tol: float = 0.001,
) -> int:
    """Tha'al-style HA + ATR band entry signal at bar i (causal).

    BUY signal when:
      - Previous HA candle closed ABOVE the upper ATR band
      - Current HA candle is green with no lower shadow (absolute bullish momentum)

    SELL signal when:
      - Previous HA candle closed BELOW the lower ATR band
      - Current HA candle is red with no upper shadow (absolute bearish momentum)

    Entry price is the standard bar's close (not HA close) — this is just a filter.
    All values at bar i depend only on bars <= i. Strictly causal.
    """
    if i < atr_period or i >= len(bars):
        return 0

    ha = heikin_ashi(bars)
    bands = ha_atr_bands(bars, atr_period=atr_period, multiplier=multiplier)
    momentum = ha_no_shadow(bars, tolerance=shadow_tol)

    ha_c = ha["ha_close"].to_numpy()
    ha_o = ha["ha_open"].to_numpy()
    upper = bands["ha_upper"].to_numpy()
    lower = bands["ha_lower"].to_numpy()
    mom_dir = momentum["ha_momentum_dir"].to_numpy()

    if not (np.isfinite(upper[i - 1]) and np.isfinite(lower[i - 1])):
        return 0

    prev_above_upper = ha_c[i - 1] > upper[i - 1]
    prev_below_lower = ha_c[i - 1] < lower[i - 1]
    current_green = ha_c[i] > ha_o[i]
    current_red = ha_c[i] < ha_o[i]
    current_bull_momentum = mom_dir[i] == 1
    current_bear_momentum = mom_dir[i] == -1

    if prev_above_upper and current_green and current_bull_momentum:
        return 1
    if prev_below_lower and current_red and current_bear_momentum:
        return -1
    return 0


def primary_events(bars: pd.DataFrame, feats: pd.DataFrame, kind: str = "breakout", **kw) -> pd.DataFrame:
    """Return events as DataFrame[entry_idx, side(+1/-1)] for the chosen primary rule."""
    if len(bars) == 0:  # e.g. an empty research slice (1m has no pre-lockbox history)
        return pd.DataFrame(columns=["entry_idx", "side"])
    if kind == "breakout":
        sig = atr_breakout_signals(bars, lookback=kw.get("lookback", 20),
                                   atr_lookback=kw.get("atr_lookback", 14),
                                   max_hold=kw.get("max_hold", 24), cooldown=kw.get("cooldown", 3))
        if sig.empty:
            return pd.DataFrame(columns=["entry_idx", "side"])
        return sig[["entry_idx", "side"]].reset_index(drop=True)

    if kind == "trend":
        # Trade WITH the regime trend, sampled every `every` bars (a real long/short rule).
        td = feats["regime_trend_dir"].to_numpy(float)
        tr = feats["regime_trend"].to_numpy(float)
        thresh = kw.get("trend_thresh", 0.5)
        every = kw.get("every", 6)
        rows = [{"entry_idx": i, "side": int(td[i])}
                for i in range(len(bars))
                if i % every == 0 and np.isfinite(tr[i]) and abs(tr[i]) >= thresh and td[i] != 0]
        return pd.DataFrame(rows, columns=["entry_idx", "side"])

    if kind == "bos":
        bos = feats["struct_bos_dir"].to_numpy(float)
        rows = [{"entry_idx": i, "side": int(bos[i])}
                for i in range(1, len(bars)) if bos[i] != 0 and bos[i] != bos[i - 1]]
        return pd.DataFrame(rows, columns=["entry_idx", "side"])

    if kind == "sweep":
        # Mean-reversion: enter in the implied direction after a liquidity sweep.
        sd = feats["liq_sweep_dir"].to_numpy(float)
        rows = [{"entry_idx": i, "side": int(sd[i])} for i in range(len(bars)) if sd[i] != 0]
        return pd.DataFrame(rows, columns=["entry_idx", "side"])

    if kind == "pullback":
        # Trend-continuation pullback entries, with a cooldown to avoid clustering
        # consecutive bars of the same dip into many overlapping events.
        cooldown = kw.get("cooldown", 3)
        rows, last = [], -10_000
        for i in range(1, len(bars)):
            s = _pullback_side(bars, feats, i)
            if s != 0 and (i - last) >= cooldown:
                rows.append({"entry_idx": i, "side": s})
                last = i
        return pd.DataFrame(rows, columns=["entry_idx", "side"])

    if kind == "rsi_revert":
        # Mean-reversion: enter when RSI crosses INTO oversold (long) / overbought (short).
        # Causal: reads mom_rsi at i and i-1 only. A distinct hypothesis from the trend/
        # breakout rules — fade extremes rather than follow momentum.
        rsi = feats["mom_rsi"].to_numpy(float)
        lo, hi = kw.get("rsi_low", 30.0), kw.get("rsi_high", 70.0)
        cooldown = kw.get("cooldown", 3)
        rows, last = [], -10_000
        for i in range(1, len(bars)):
            if not (np.isfinite(rsi[i]) and np.isfinite(rsi[i - 1])):
                continue
            s = 0
            if rsi[i - 1] >= lo and rsi[i] < lo:
                s = 1
            elif rsi[i - 1] <= hi and rsi[i] > hi:
                s = -1
            if s != 0 and (i - last) >= cooldown:
                rows.append({"entry_idx": i, "side": s})
                last = i
        return pd.DataFrame(rows, columns=["entry_idx", "side"])

    if kind == "thaal_ha_atr":
        # Tha'al-style HA + ATR band entries with cooldown.
        # Precompute HA/bands/momentum once for efficiency (O(n) not O(n^2)).
        cooldown = kw.get("cooldown", 3)
        atr_period = kw.get("atr_period", 10)
        multiplier = kw.get("multiplier", 3.0)
        shadow_tol = kw.get("shadow_tol", 0.001)

        ha = heikin_ashi(bars)
        bands = ha_atr_bands(bars, atr_period=atr_period, multiplier=multiplier)
        momentum = ha_no_shadow(bars, tolerance=shadow_tol)

        ha_c = ha["ha_close"].to_numpy()
        ha_o = ha["ha_open"].to_numpy()
        upper = bands["ha_upper"].to_numpy()
        lower = bands["ha_lower"].to_numpy()
        mom_dir = momentum["ha_momentum_dir"].to_numpy()

        rows, last = [], -10_000
        for i in range(atr_period, len(bars)):
            if not (np.isfinite(upper[i - 1]) and np.isfinite(lower[i - 1])):
                continue

            prev_above_upper = ha_c[i - 1] > upper[i - 1]
            prev_below_lower = ha_c[i - 1] < lower[i - 1]
            current_green = ha_c[i] > ha_o[i]
            current_red = ha_c[i] < ha_o[i]
            current_bull_momentum = mom_dir[i] == 1
            current_bear_momentum = mom_dir[i] == -1

            s = 0
            if prev_above_upper and current_green and current_bull_momentum:
                s = 1
            elif prev_below_lower and current_red and current_bear_momentum:
                s = -1

            if s != 0 and (i - last) >= cooldown:
                rows.append({"entry_idx": i, "side": s})
                last = i
        return pd.DataFrame(rows, columns=["entry_idx", "side"])

    # ------------------------------------------------------------------ #
    # User-requested scalping strategies (causal; read feats at bar i only).
    # ------------------------------------------------------------------ #
    if kind in {"ema_stoch", "bb_rsi", "liq_grab", "ob_fvg", "confluence", "confluence_ha",
                "confluence_ha_pullback",
                "vwap_revert", "supertrend_adx", "wae_squeeze", "synth", "ict", "ha_reversal"}:
        return _scalping_events(bars, feats, kind, **kw)
    if kind == "orb":
        return _orb_events(bars, **kw)
    if kind == "crt":
        return _crt_events(bars, **kw)
    if kind == "synth2":
        return _synth2_events(bars, feats, **kw)

    raise ValueError(f"unknown primary kind {kind!r}")


def _orb_events(
    bars: pd.DataFrame,
    *,
    open_hour: int = 7,
    or_minutes: int = 30,
    session_end_hour: int = 16,
    orb_rr: float = 1.5,
    buffer_frac: float = 0.1,
    **_,
) -> pd.DataFrame:
    """Session Opening-Range Breakout with MEASURED, event-specific SL/TP (causal).

    Designed to beat the cost wall that kills micro-scalps: it targets a move sized to
    the opening-range height (typically several times the round-trip cost), entering only
    on the first decisive break of the session's opening range.

    - Opening range = high/low of the first ``or_minutes`` after the ``open_hour`` UTC
      session open (London 07:00 by default).
    - Entry: first session bar (before ``session_end_hour``) whose CLOSE breaks the OR
      high (long) or low (short). One trade per day.
    - SL (measured): the opposite OR edge minus/plus a ``buffer_frac`` of the range — the
      structural invalidation of the breakout.
    - TP (measured): ``orb_rr`` x the OR height in the break direction.

    Causal: the OR is built only from bars inside the opening window; the break and the
    SL/TP levels are known at the entry bar's close. Returns entry_idx, side, sl_level,
    tp_level (per-event levels consumed via barrier_mode='event')."""
    from collections import defaultdict

    t = pd.to_datetime(bars["time_utc"], utc=True)
    mod = (t.dt.hour * 60 + t.dt.minute).to_numpy(int)  # minute-of-day (UTC)
    day = t.dt.floor("D").to_numpy()
    high = bars["high"].to_numpy(float)
    low = bars["low"].to_numpy(float)
    close = bars["close"].to_numpy(float)

    open_min = open_hour * 60
    or_end_min = open_min + or_minutes
    sess_end_min = session_end_hour * 60

    by_day: dict = defaultdict(list)
    for i in range(len(bars)):
        by_day[day[i]].append(i)

    rows = []
    for _d, idxs in by_day.items():
        or_bars = [i for i in idxs if open_min <= mod[i] < or_end_min]
        if not or_bars:
            continue
        orh = max(high[i] for i in or_bars)
        orl = min(low[i] for i in or_bars)
        rng = orh - orl
        if rng <= 0:
            continue
        buf = buffer_frac * rng
        for i in idxs:
            if not (or_end_min <= mod[i] < sess_end_min):
                continue
            if close[i] > orh:
                # entry zone = retest band between the broken OR high (anchor) and the
                # breakout close; a pullback into it is a better-located, lower-risk fill.
                rows.append({"entry_idx": i, "side": 1, "sl_level": orl - buf,
                             "tp_level": close[i] + orb_rr * rng,
                             "anchor_price": orh, "entry_zone_low": orh, "entry_zone_high": close[i]})
                break
            if close[i] < orl:
                rows.append({"entry_idx": i, "side": -1, "sl_level": orh + buf,
                             "tp_level": close[i] - orb_rr * rng,
                             "anchor_price": orl, "entry_zone_low": close[i], "entry_zone_high": orl})
                break
    rows.sort(key=lambda r: r["entry_idx"])
    return pd.DataFrame(rows, columns=["entry_idx", "side", "sl_level", "tp_level",
                                       "anchor_price", "entry_zone_low", "entry_zone_high"])


def _synth2_events(bars: pd.DataFrame, feats: pd.DataFrame, *, rr: float = 2.0,
                   pullback_bars: int = 8, buffer_frac: float = 0.10,
                   wae_sensitivity: float = 150.0, **kw) -> pd.DataFrame:
    """Refined `synth` with BETTER entry zones + a MEASURED stop (event SL/TP, causal).

    Signal (same as synth): TTM-squeeze RELEASE + WAE momentum, London session, live vol.
    Improvement #1 (entry zone): instead of chasing the breakout close, wait for price to
    PULL BACK to the value line (the squeeze mean / Bollinger basis) within ``pullback_bars``
    — a better location with smaller risk. No pullback -> no trade (no chasing).
    Improvement #2 (measured stop): SL = the OPPOSITE edge of the squeeze range itself (the
    structural invalidation of the breakout) +/- a buffer that scales with the range — not
    an arbitrary ATR multiple. TP = rr x the (now smaller) risk.
    """
    n = len(bars)
    close = bars["close"].astype(float)
    high = bars["high"].to_numpy(float)
    low = bars["low"].to_numpy(float)
    c = close.to_numpy(float)
    macd = close.ewm(span=20, adjust=False).mean() - close.ewm(span=40, adjust=False).mean()
    t1 = ((macd - macd.shift(1)) * wae_sensitivity).to_numpy(float)
    basis = close.rolling(20, min_periods=20).mean()
    sd = close.rolling(20, min_periods=20).std()
    bb_u, bb_l = (basis + 2 * sd).to_numpy(), (basis - 2 * sd).to_numpy()
    tr = (bars["high"] - bars["low"]).rolling(20, min_periods=20).mean()
    kc_u, kc_l = (basis + 1.5 * tr).to_numpy(), (basis - 1.5 * tr).to_numpy()
    sqz = (bb_u < kc_u) & (bb_l > kc_l)
    expl = bb_u - bb_l
    mid = basis.to_numpy(float)
    tt = pd.to_datetime(bars["time_utc"], utc=True)
    mod = (tt.dt.hour * 60 + tt.dt.minute).to_numpy(int)
    atrz = feats["regime_atr_z"].to_numpy(float) if "regime_atr_z" in feats.columns else np.full(n, np.nan)
    lon_s, lon_e = kw.get("lon_start", 420), kw.get("lon_end", 960)

    rows, last = [], -10_000
    for i in range(21, n):
        if not (lon_s <= mod[i] < lon_e and np.isfinite(atrz[i]) and atrz[i] >= 0.0):
            continue
        if not (sqz[i - 1] and not sqz[i] and np.isfinite(t1[i]) and abs(t1[i]) > expl[i]):
            continue
        side = 1 if t1[i] > 0 else -1
        # squeeze range = consecutive squeeze bars ending at i-1 (the consolidation).
        r0 = i - 1
        while r0 > 0 and sqz[r0 - 1]:
            r0 -= 1
        sq_hi = high[r0:i].max()
        sq_lo = low[r0:i].min()
        rng = sq_hi - sq_lo
        if rng <= 0 or not np.isfinite(mid[i]):
            continue
        buf = buffer_frac * rng
        value = mid[i]  # the pullback target (Bollinger basis = squeeze mean)
        # wait for a pullback to the value line within the next pullback_bars (causal).
        ej = -1
        for j in range(i + 1, min(i + pullback_bars, n - 1) + 1):
            if (side > 0 and low[j] <= value) or (side < 0 and high[j] >= value):
                ej = j
                break
        if ej < 0:
            continue
        entry = c[ej]
        sl = (sq_lo - buf) if side > 0 else (sq_hi + buf)
        risk = (entry - sl) if side > 0 else (sl - entry)
        if risk <= 0:
            continue
        tp = entry + rr * risk * side
        if (ej - last) >= 1:
            # entry zone = band around the value line (squeeze mean = anchor) where the
            # pullback is valid; entry fills on a touch of it, not on chasing the breakout.
            rows.append({"entry_idx": ej, "side": side, "sl_level": sl, "tp_level": tp,
                         "anchor_price": value,
                         "entry_zone_low": value - buf, "entry_zone_high": value + buf})
            last = ej
    return pd.DataFrame(rows, columns=["entry_idx", "side", "sl_level", "tp_level",
                                       "anchor_price", "entry_zone_low", "entry_zone_high"])


def _crt_events(bars: pd.DataFrame, *, range_lookback: int = 12, buffer_frac: float = 0.05,
                **_) -> pd.DataFrame:
    """Candle Range Theory: a reference range, a manipulation sweep of one extreme, then a
    reversal back inside — targeting the OPPOSITE extreme. Measured event SL/TP (causal).

    - Reference range = high/low of the prior ``range_lookback`` bars (excludes bar i).
    - Manipulation + reversal at bar i:
        * swept the LOW (low[i] < range_lo) and CLOSED back inside (close[i] > range_lo) -> LONG
        * swept the HIGH (high[i] > range_hi) and CLOSED back inside (close[i] < range_hi) -> SHORT
    - SL: just beyond the swept extreme (the manipulation wick) + a buffer.
    - TP: the opposite range extreme (the liquidity the move is drawn toward).
    Causal: the range uses bars < i; the sweep/close are read at bar i. Returns
    entry_idx, side, sl_level, tp_level (consumed via barrier_mode='event')."""
    n = len(bars)
    high = bars["high"].to_numpy(float)
    low = bars["low"].to_numpy(float)
    close = bars["close"].to_numpy(float)
    rows, last = [], -10_000
    for i in range(range_lookback, n):
        rng_hi = high[i - range_lookback:i].max()
        rng_lo = low[i - range_lookback:i].min()
        rng = rng_hi - rng_lo
        if rng <= 0:
            continue
        buf = buffer_frac * rng
        s, sl, tp, anchor, z_lo, z_hi = 0, 0.0, 0.0, 0.0, 0.0, 0.0
        if low[i] < rng_lo and close[i] > rng_lo:
            # swept the range low (anchor) and reclaimed it; zone = reclaimed-low .. close.
            s, sl, tp, anchor, z_lo, z_hi = 1, low[i] - buf, rng_hi, rng_lo, rng_lo, close[i]
        elif high[i] > rng_hi and close[i] < rng_hi:
            s, sl, tp, anchor, z_lo, z_hi = -1, high[i] + buf, rng_lo, rng_hi, close[i], rng_hi
        if s != 0 and (i - last) >= 1 and (tp - close[i]) * s > 0:
            rows.append({"entry_idx": i, "side": s, "sl_level": sl, "tp_level": tp,
                         "anchor_price": anchor, "entry_zone_low": z_lo, "entry_zone_high": z_hi})
            last = i
    return pd.DataFrame(rows, columns=["entry_idx", "side", "sl_level", "tp_level",
                                       "anchor_price", "entry_zone_low", "entry_zone_high"])


def _col(feats: pd.DataFrame, name: str, n: int) -> np.ndarray:
    return feats[name].to_numpy(float) if name in feats.columns else np.full(n, np.nan)


def _scalping_events(bars: pd.DataFrame, feats: pd.DataFrame, kind: str, **kw) -> pd.DataFrame:
    """Causal entry generators for the requested SMC/oscillator scalping setups.

    Every decision at bar ``i`` reads only bar ``i`` (and i-1) of price + the causal
    feature frame — no future bars. Cooldown avoids clustering near-identical events.
    """
    n = len(bars)
    c = bars["close"].to_numpy(float)
    cooldown = kw.get("cooldown", 3)
    rows: list[dict] = []
    last = -10_000

    if kind == "ema_stoch":
        # EMA200 trend + StochRSI crossing out of an extreme (classic momentum pullback).
        span = kw.get("ema_span", 200)
        ema = bars["close"].astype(float).ewm(span=span, adjust=False, min_periods=span).mean().to_numpy()
        st = _col(feats, "mom_stoch_rsi", n)  # [0,1]
        lo_k, hi_k = kw.get("stoch_low", 0.2), kw.get("stoch_high", 0.8)
        for i in range(1, n):
            if not (np.isfinite(ema[i]) and np.isfinite(st[i]) and np.isfinite(st[i - 1])):
                continue
            s = 0
            if c[i] > ema[i] and st[i - 1] <= lo_k < st[i]:
                s = 1
            elif c[i] < ema[i] and st[i - 1] >= hi_k > st[i]:
                s = -1
            if s != 0 and (i - last) >= cooldown:
                rows.append({"entry_idx": i, "side": s}); last = i

    elif kind == "bb_rsi":
        # Range mean-reversion: Bollinger-band touch + RSI extreme.
        period, mult = kw.get("bb_period", 20), kw.get("bb_mult", 2.0)
        close = bars["close"].astype(float)
        mid = close.rolling(period, min_periods=period).mean()
        sd = close.rolling(period, min_periods=period).std()
        upper = (mid + mult * sd).to_numpy(); lower = (mid - mult * sd).to_numpy()
        rsi = _col(feats, "mom_rsi", n)  # [0,100]
        for i in range(1, n):
            if not (np.isfinite(upper[i]) and np.isfinite(rsi[i])):
                continue
            s = 0
            if c[i] <= lower[i] and rsi[i] < kw.get("rsi_low", 30.0):
                s = 1
            elif c[i] >= upper[i] and rsi[i] > kw.get("rsi_high", 70.0):
                s = -1
            if s != 0 and (i - last) >= cooldown:
                rows.append({"entry_idx": i, "side": s}); last = i

    elif kind == "liq_grab":
        # Liquidity sweep + micro break-of-structure confirming the reversal.
        sweep = _col(feats, "liq_sweep_dir", n)
        bos = _col(feats, "struct_bos_dir", n)
        for i in range(1, n):
            if sweep[i] != 0 and bos[i] == sweep[i] and (i - last) >= cooldown:
                rows.append({"entry_idx": i, "side": int(sweep[i])}); last = i

    elif kind == "ob_fvg":
        # Break of structure + retest into an order block that sits on a fair-value gap.
        bos = _col(feats, "struct_bos_dir", n)
        in_ob = _col(feats, "smc_in_ob", n)
        in_fvg = _col(feats, "smc_in_fvg", n)
        for i in range(1, n):
            if bos[i] != 0 and in_ob[i] > 0 and in_fvg[i] != 0 and (i - last) >= cooldown:
                rows.append({"entry_idx": i, "side": int(np.sign(bos[i]))}); last = i

    elif kind in ("confluence", "confluence_ha", "confluence_ha_pullback"):
        # Weighted 5-condition score (Trend .25 / Liquidity .25 / BOS .20 / FVG .15 /
        # Volume .15); emit when the aligned score clears the threshold (default 0.85).
        # ``confluence_ha`` ALSO requires a Heikin-Ashi momentum candle in the trade
        # direction at entry (no opposite shadow) — the best in-sample merge found.
        # ``confluence_ha_pullback`` keeps the same confluence gate but avoids chasing:
        # after a trigger bar, wait a few bars for a pullback into value (50% retrace or
        # FVG touch), then emit the entry at that pullback bar.
        thresh = kw.get("score_threshold", 0.85)
        vol_z_min = kw.get("vol_z_min", 1.0)
        pullback_bars = int(kw.get("pullback_bars", 5))
        retrace_frac = float(kw.get("retrace_frac", 0.5))
        min_retrace_frac = float(kw.get("min_retrace_frac", 0.2))
        bos = _col(feats, "struct_bos_dir", n)
        tdir = _col(feats, "regime_trend_dir", n)
        casc = _col(feats, "trend_ema_cascade", n)
        sweep = _col(feats, "liq_sweep_dir", n)
        sweep_recent = _col(feats, "liq_sweep_recent", n)
        in_fvg = _col(feats, "smc_in_fvg", n)
        volz = _col(feats, "vol_tick_z", n)
        ha_dir = (ha_no_shadow(bars, tolerance=kw.get("shadow_tol", 0.001))["ha_momentum_dir"].to_numpy(float)
                  if kind == "confluence_ha" else None)
        high = bars["high"].to_numpy(float)
        low = bars["low"].to_numpy(float)
        open_ = bars["open"].to_numpy(float)
        for i in range(1, n):
            side = int(bos[i]) if bos[i] != 0 else (int(np.sign(tdir[i])) if np.isfinite(tdir[i]) else 0)
            if side == 0:
                continue
            if ha_dir is not None and ha_dir[i] != side:  # HA momentum must confirm
                continue
            score = 0.0
            if np.isfinite(casc[i]) and np.sign(casc[i]) == side:
                score += 0.25
            elif np.isfinite(tdir[i]) and np.sign(tdir[i]) == side:
                score += 0.25
            if sweep[i] == side or (np.isfinite(sweep_recent[i]) and sweep_recent[i] > 0):
                score += 0.25
            if bos[i] == side:
                score += 0.20
            if np.isfinite(in_fvg[i]) and in_fvg[i] != 0:
                score += 0.15
            if np.isfinite(volz[i]) and volz[i] >= vol_z_min:
                score += 0.15
            if score < thresh:
                continue
            if kind != "confluence_ha_pullback":
                if (i - last) >= cooldown:
                    rows.append({"entry_idx": i, "side": side}); last = i
                continue
            # Pullback entry logic for 5m noise: trigger -> wait for value re-entry.
            swing = max(high[i] - low[i], 1e-12)
            entry_trigger = c[i]
            target_retrace = retrace_frac * swing
            min_retrace = min_retrace_frac * swing
            ej = -1
            z_lo = z_hi = np.nan
            anchor = np.nan
            # Use FVG boundary as a value anchor when available; otherwise 50% candle retrace.
            if side > 0:
                fvg_anchor = low[i] if np.isfinite(in_fvg[i]) and in_fvg[i] > 0 else np.nan
                retrace_level = entry_trigger - target_retrace
                min_level = entry_trigger - min_retrace
                anchor = fvg_anchor if np.isfinite(fvg_anchor) else retrace_level
                z_lo, z_hi = min(anchor, min_level), entry_trigger
                for j in range(i + 1, min(i + pullback_bars, n - 1) + 1):
                    if low[j] <= anchor and (j - last) >= cooldown:
                        ej = j
                        break
            else:
                fvg_anchor = high[i] if np.isfinite(in_fvg[i]) and in_fvg[i] < 0 else np.nan
                retrace_level = entry_trigger + target_retrace
                min_level = entry_trigger + min_retrace
                anchor = fvg_anchor if np.isfinite(fvg_anchor) else retrace_level
                z_lo, z_hi = entry_trigger, max(anchor, min_level)
                for j in range(i + 1, min(i + pullback_bars, n - 1) + 1):
                    if high[j] >= anchor and (j - last) >= cooldown:
                        ej = j
                        break
            if ej >= 0:
                rows.append(
                    {
                        "entry_idx": ej,
                        "side": side,
                        "anchor_price": float(anchor),
                        "entry_zone_low": float(min(z_lo, z_hi)),
                        "entry_zone_high": float(max(z_lo, z_hi)),
                        "trigger_idx": i,
                        "trigger_open": float(open_[i]),
                        "trigger_close": float(c[i]),
                    }
                )
                last = ej

    elif kind == "vwap_revert":
        # Fade stretched price: enter back toward daily VWAP from beyond its std-bands.
        bp = _col(feats, "vwap_band_pos", n)
        k = kw.get("band_k", 1.0)
        for i in range(1, n):
            if not np.isfinite(bp[i]):
                continue
            s = 1 if bp[i] < -k else (-1 if bp[i] > k else 0)
            if s != 0 and (i - last) >= cooldown:
                rows.append({"entry_idx": i, "side": s}); last = i

    elif kind == "supertrend_adx":
        # Web "high win rate" recipe: Supertrend FLIP, confirmed by ADX>=adx_min and the
        # EMA200 trend filter (trade only with the higher-timeframe direction).
        span = kw.get("ema_span", 200)
        ema = bars["close"].astype(float).ewm(span=span, adjust=False, min_periods=span).mean().to_numpy()
        stdir = _col(feats, "trend_supertrend_dir", n)
        adx = _col(feats, "trend_strength", n)
        adx_min = kw.get("adx_min", 25.0)
        for i in range(1, n):
            if not (np.isfinite(ema[i]) and np.isfinite(adx[i]) and adx[i] >= adx_min):
                continue
            s = 0
            if stdir[i] == 1 and stdir[i - 1] != 1 and c[i] > ema[i]:
                s = 1
            elif stdir[i] == -1 and stdir[i - 1] != -1 and c[i] < ema[i]:
                s = -1
            if s != 0 and (i - last) >= cooldown:
                rows.append({"entry_idx": i, "side": s}); last = i

    elif kind == "wae_squeeze":
        # The popular "secret" combo: Waddah Attar Explosion (momentum) firing on a TTM
        # Squeeze RELEASE (Bollinger exits Keltner). Momentum-breakout out of compression.
        close = bars["close"].astype(float)
        sens = kw.get("wae_sensitivity", 150.0)
        macd = close.ewm(span=20, adjust=False).mean() - close.ewm(span=40, adjust=False).mean()
        t1 = ((macd - macd.shift(1)) * sens).to_numpy(float)  # WAE explosion bar (signed)
        mid = close.rolling(20, min_periods=20).mean()
        sd = close.rolling(20, min_periods=20).std()
        bb_u, bb_l = (mid + 2 * sd), (mid - 2 * sd)
        tr = (bars["high"] - bars["low"]).rolling(20, min_periods=20).mean()
        kc_u, kc_l = (mid + 1.5 * tr), (mid - 1.5 * tr)
        sqz = ((bb_u < kc_u) & (bb_l > kc_l)).to_numpy(bool)  # squeeze ON
        expl = (bb_u - bb_l).to_numpy(float)  # WAE explosion (volatility) line
        for i in range(1, n):
            released = bool(sqz[i - 1] and not sqz[i])  # squeeze just fired
            if not (released and np.isfinite(t1[i]) and np.isfinite(expl[i])):
                continue
            if abs(t1[i]) <= expl[i]:  # momentum must exceed the explosion line
                continue
            s = 1 if t1[i] > 0 else -1
            if (i - last) >= cooldown:
                rows.append({"entry_idx": i, "side": s}); last = i

    elif kind == "synth":
        # Synthesized from the cross-strategy diagnosis: the ONLY conditions with positive
        # net were momentum-breakout entries, in the London session, with live volatility
        # (high-vol regime). So: EARLY entry on a TTM-squeeze RELEASE confirmed by WAE
        # momentum, gated to London hours and non-dead volatility. Mean-reversion (negative
        # gross everywhere) is excluded by construction. side = momentum direction.
        close = bars["close"].astype(float)
        macd = close.ewm(span=20, adjust=False).mean() - close.ewm(span=40, adjust=False).mean()
        t1 = ((macd - macd.shift(1)) * kw.get("wae_sensitivity", 150.0)).to_numpy(float)
        mid = close.rolling(20, min_periods=20).mean()
        sd = close.rolling(20, min_periods=20).std()
        bb_u, bb_l = (mid + 2 * sd), (mid - 2 * sd)
        tr = (bars["high"] - bars["low"]).rolling(20, min_periods=20).mean()
        kc_u, kc_l = (mid + 1.5 * tr), (mid - 1.5 * tr)
        sqz = ((bb_u < kc_u) & (bb_l > kc_l)).to_numpy(bool)
        expl = (bb_u - bb_l).to_numpy(float)
        tt = pd.to_datetime(bars["time_utc"], utc=True)
        mod = (tt.dt.hour * 60 + tt.dt.minute).to_numpy(int)
        atrz = _col(feats, "regime_atr_z", n)
        z_min = kw.get("z_min", 0.0)
        lon_s, lon_e = kw.get("lon_start", 420), kw.get("lon_end", 960)  # 07:00-16:00 UTC
        for i in range(1, n):
            if not (lon_s <= mod[i] < lon_e):
                continue
            if not (np.isfinite(atrz[i]) and atrz[i] >= z_min):  # avoid dead volatility
                continue
            released = bool(sqz[i - 1] and not sqz[i])
            if not (released and np.isfinite(t1[i]) and np.isfinite(expl[i]) and abs(t1[i]) > expl[i]):
                continue
            s = 1 if t1[i] > 0 else -1
            if (i - last) >= cooldown:
                rows.append({"entry_idx": i, "side": s}); last = i

    elif kind == "ict":
        # ICT model: a liquidity SWEEP inside a killzone, with a fair-value gap and a
        # displacement candle (strong expansion). Enter the implied reversal direction.
        tt = pd.to_datetime(bars["time_utc"], utc=True)
        mod = (tt.dt.hour * 60 + tt.dt.minute).to_numpy(int)
        sweep = _col(feats, "liq_sweep_dir", n)
        in_fvg = _col(feats, "smc_in_fvg", n)
        expand = _col(feats, "volx_expansion_ratio", n)
        kz_s, kz_e = kw.get("kz_start", 420), kw.get("kz_end", 960)  # London+NY killzones
        disp_min = kw.get("disp_min", 1.3)
        for i in range(1, n):
            if not (kz_s <= mod[i] < kz_e):
                continue
            if sweep[i] == 0 or not np.isfinite(in_fvg[i]) or in_fvg[i] == 0:
                continue
            if not (np.isfinite(expand[i]) and expand[i] >= disp_min):  # displacement
                continue
            if (i - last) >= cooldown:
                rows.append({"entry_idx": i, "side": int(sweep[i])}); last = i

    elif kind == "ha_reversal":
        # Reversal momentum on Heikin-Ashi: a RUN of one HA colour (exhaustion), then the
        # first strong opposite HA candle with NO opposite shadow (momentum entering at the
        # START of the reversal). Optional RSI confirmation. Enters early, by design.
        ha = heikin_ashi(bars)
        mom = ha_no_shadow(bars, tolerance=kw.get("shadow_tol", 0.001))
        ha_c = ha["ha_close"].to_numpy(float)
        ha_o = ha["ha_open"].to_numpy(float)
        mdir = mom["ha_momentum_dir"].to_numpy(float)
        rsi = _col(feats, "mom_rsi", n)
        run = kw.get("min_run", 3)
        use_rsi = kw.get("use_rsi", True)
        for i in range(run + 1, n):
            prior_bear = all(ha_c[i - j] < ha_o[i - j] for j in range(1, run + 1))
            prior_bull = all(ha_c[i - j] > ha_o[i - j] for j in range(1, run + 1))
            s = 0
            if prior_bear and ha_c[i] > ha_o[i] and mdir[i] == 1:
                if not use_rsi or (np.isfinite(rsi[i]) and rsi[i] < 50):  # bounce from weakness
                    s = 1
            elif prior_bull and ha_c[i] < ha_o[i] and mdir[i] == -1:
                if not use_rsi or (np.isfinite(rsi[i]) and rsi[i] > 50):
                    s = -1
            if s != 0 and (i - last) >= cooldown:
                rows.append({"entry_idx": i, "side": s}); last = i

    if kind == "confluence_ha_pullback":
        cols = ["entry_idx", "side", "anchor_price", "entry_zone_low", "entry_zone_high",
                "trigger_idx", "trigger_open", "trigger_close"]
        return pd.DataFrame(rows, columns=cols)
    return pd.DataFrame(rows, columns=["entry_idx", "side"])
