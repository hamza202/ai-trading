"""Feature registry — the single auditable list of admissible features.

Each entry carries the feature-contract metadata. `status` starts "pending" and
becomes "keep"/"drop" after the OOS ablation (backtest-protocol). Definitions and
hypotheses live in each feature module's docstring; this is the index of record.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class FeatureSpec:
    name: str
    version: int
    lookback: int          # max bars of history needed
    confirm_lag: int       # bars of confirmation lag (0 = none)
    hypothesis: str
    status: str = "pending"  # pending | keep | drop


FEATURE_REGISTRY: list[FeatureSpec] = [
    FeatureSpec("fd_logclose", 1, 200, 0,
                "Fractionally-differenced log price is stationary but keeps memory of trend/level."),
    FeatureSpec("regime_atr_pct", 1, 14, 0, "Volatility as a fraction of price conditions setup quality."),
    FeatureSpec("regime_vol_compression", 1, 100, 0, "Compression precedes expansion; affects barrier hit odds."),
    FeatureSpec("regime_atr_z", 1, 100, 0, "Abnormally high vol (news) changes win odds."),
    FeatureSpec("regime_trend", 1, 50, 0, "HTF trend strength favors trend-aligned setups."),
    FeatureSpec("regime_trend_dir", 1, 50, 0, "Trend direction = bias alignment check."),
    FeatureSpec("regime_code", 1, 100, 0, "Discrete regime (ranging/trending/high-vol) modulates edge."),
    FeatureSpec("struct_dist_swing_high", 1, 7, 3, "Proximity to confirmed resistance affects upside room."),
    FeatureSpec("struct_dist_swing_low", 1, 7, 3, "Proximity to confirmed support affects downside risk."),
    FeatureSpec("struct_bos_dir", 1, 7, 3, "Break of structure signals trend continuation."),
    FeatureSpec("struct_bars_since_bos", 1, 7, 3, "Freshness of a structural break decays its edge."),
    FeatureSpec("struct_choch", 1, 7, 3, "Change of character flags potential reversal setups."),
    FeatureSpec("liq_sweep_dir", 1, 7, 3, "Stop-hunt sweeps often precede reversals (direction)."),
    FeatureSpec("liq_sweep_recent", 1, 19, 3, "A recent sweep raises reversal-setup probability."),
    FeatureSpec("liq_dist_prior_day_high", 1, 1440, 0, "Prior-day high is a liquidity magnet/target."),
    FeatureSpec("liq_dist_prior_day_low", 1, 1440, 0, "Prior-day low is a liquidity magnet/target."),
    FeatureSpec("smc_in_fvg", 1, 50, 0, "Trading inside an imbalance may mean-revert/continue."),
    FeatureSpec("smc_dist_bull_fvg", 1, 50, 0, "Distance to bullish imbalance = potential support."),
    FeatureSpec("smc_dist_bear_fvg", 1, 50, 0, "Distance to bearish imbalance = potential resistance."),
    FeatureSpec("smc_in_ob", 1, 50, 3, "Order-block retest is a common entry context."),
    FeatureSpec("smc_dist_bull_ob", 1, 50, 3, "Distance to bullish order block = potential support."),
    FeatureSpec("smc_dist_bear_ob", 1, 50, 3, "Distance to bearish order block = potential resistance."),
    FeatureSpec("vol_tick_z", 1, 50, 0, "Tick-volume spikes mark participation/exhaustion (proxy)."),
    FeatureSpec("vol_cvd_norm", 1, 20, 0, "Signed-volume momentum proxies order-flow pressure."),
    FeatureSpec("session_asia", 1, 0, 0, "Gold behaves differently by session (Asia)."),
    FeatureSpec("session_london", 1, 0, 0, "London session volatility profile."),
    FeatureSpec("session_newyork", 1, 0, 0, "NY session volatility profile."),
    FeatureSpec("session_overlap", 1, 0, 0, "London/NY overlap is the highest-liquidity window."),

    # --- Phase 1 fusion features (pending OOS ablation in Phase 5) ------------ #
    # Trend engine
    FeatureSpec("trend_ema_cascade", 1, 200, 0,
                "A stacked EMA20/50/200 fan marks an established trend regime."),
    FeatureSpec("trend_ema_slope", 1, 205, 0,
                "Steeper mid-EMA slope (ATR units) = stronger directional momentum."),
    FeatureSpec("trend_supertrend_dir", 1, 10, 0,
                "Supertrend direction is a clean trailing trend filter."),
    FeatureSpec("trend_supertrend_dist", 1, 10, 0,
                "Distance to the Supertrend line proxies extension vs continuation."),
    FeatureSpec("trend_hh_hl", 1, 7, 3,
                "Confirmed HH+HL / LH+LL Dow structure persists and aligns trades."),
    FeatureSpec("trend_strength", 1, 28, 0,
                "High ADX marks a directional (non-choppy) regime for trend setups."),
    # Momentum engine
    FeatureSpec("mom_rsi", 1, 14, 0, "Momentum extremes (overbought/oversold) condition setup quality."),
    FeatureSpec("mom_macd_hist", 1, 35, 0, "Volatility-scaled MACD momentum separates trend from chop."),
    FeatureSpec("mom_stoch_rsi", 1, 28, 0, "RSI position within its recent range flags exhaustion early."),
    FeatureSpec("mom_rsi_div", 1, 50, 3, "Momentum/price divergence at confirmed swings precedes reversals."),
    # Volatility engine
    FeatureSpec("volx_bb_width", 1, 20, 0, "Bollinger width proxies squeeze->expansion volatility regime."),
    FeatureSpec("volx_expansion_ratio", 1, 14, 0, "An expanding candle marks initiative entering the market."),
    # Price-action engine
    FeatureSpec("pa_pin_bar", 1, 1, 0, "A long rejection wick marks a failed-discovery reversal."),
    FeatureSpec("pa_engulfing", 1, 2, 0, "An engulfing body signals momentum transfer to that side."),
    FeatureSpec("pa_body_ratio", 1, 1, 0, "High body fraction = conviction bar; low = indecision."),
    FeatureSpec("pa_compression", 1, 11, 0, "Volatility compression precedes expansion/breakout."),
    FeatureSpec("pa_breakout_candle", 1, 11, 0, "Decisive close beyond a prior-N extreme confirms a range break."),
    # SMC gap + fake-breakout
    FeatureSpec("smc_equal_highs", 1, 50, 3, "Equal highs mark engineered liquidity drawing price up to sweep."),
    FeatureSpec("smc_equal_lows", 1, 50, 3, "Equal lows mark sell-side liquidity drawing price down to sweep."),
    FeatureSpec("liq_fake_breakout", 1, 20, 3,
                "A wick piercing liquidity then closing back inside on weak volume = grab-and-reject."),
    # Phase 2 multi-timeframe confirmation (right-closed HTF, no look-ahead)
    FeatureSpec("htf_trend_dir", 1, 50, 0,
                "Trading with the higher-timeframe trend (last closed HTF bar) raises trade quality."),
    FeatureSpec("htf_bos_dir", 1, 50, 3,
                "A higher-timeframe break-of-structure biases lower-timeframe continuation."),

    # --- Round-4 context hypotheses (pending OOS ablation in the research loop) ---- #
    FeatureSpec("ctx_tod_sin", 1, 0, 0, "Intraday seasonality: cyclical time-of-day (sin)."),
    FeatureSpec("ctx_tod_cos", 1, 0, 0, "Intraday seasonality: cyclical time-of-day (cos)."),
    FeatureSpec("ctx_dow_sin", 1, 0, 0, "Weekday effects: cyclical day-of-week (sin)."),
    FeatureSpec("ctx_dow_cos", 1, 0, 0, "Weekday effects: cyclical day-of-week (cos)."),
    FeatureSpec("ctx_range_pos", 1, 20, 0, "Position in the trailing range separates breakout vs mean-reversion."),
    FeatureSpec("ctx_dist_round_atr", 1, 14, 0, "Proximity to round-number levels (in ATR units) conditions reactions."),
    FeatureSpec("ctx_htf_rsi", 1, 60, 0, "Higher-timeframe momentum (RSI of last closed HTF bar) conditions continuation."),

    # --- VWAP family (daily-anchored, causal; pending OOS ablation) ---------------- #
    FeatureSpec("vwap_dist_atr", 1, 1, 0, "Distance from daily VWAP (ATR units) = premium/discount vs fair value."),
    FeatureSpec("vwap_band_pos", 1, 1, 0, "Position vs daily VWAP std-bands flags stretched (fade) vs breakout."),

    # --- Macro / economic-calendar (causal scheduling; neutral until data ingested) -- #
    FeatureSpec("macro_mins_to_high", 1, 0, 0, "Minutes to next scheduled high-impact event (schedule known ahead)."),
    FeatureSpec("macro_mins_since_high", 1, 0, 0, "Minutes since last high-impact event."),
    FeatureSpec("macro_in_window", 1, 0, 0, "Inside a high-impact news window — setups behave differently."),

    # --- Fundamental gold drivers (FRED, causal release-lagged; neutral until ingested) -- #
    FeatureSpec("fund_real_yield", 1, 0, 1, "10Y real yield (TIPS) — gold's primary inverse driver."),
    FeatureSpec("fund_real_yield_chg5", 1, 5, 1, "5-day change in real yield (rising = headwind for gold)."),
    FeatureSpec("fund_dollar_chg5", 1, 5, 1, "5-day % change in the broad US dollar index (USD up ~ gold down)."),
]


def feature_columns() -> list[str]:
    return [f.name for f in FEATURE_REGISTRY]
