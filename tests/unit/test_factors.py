"""Factor-breakdown + market-safety + regime->strategy switch tests."""
import pandas as pd

from backend.engine.decide import select_primary_kind
from backend.engine.factors import factor_breakdown, market_safety


def test_factor_alignment_long():
    row = pd.Series({
        "trend_ema_cascade": 1, "trend_supertrend_dir": 1, "trend_hh_hl": 1,
        "trend_ema_slope": 0.5, "regime_trend_dir": 1,
        "mom_macd_hist": 0.2, "mom_rsi": 60, "mom_stoch_rsi": 0.7, "mom_rsi_div": 0,
        "htf_trend_dir": 1, "htf_bos_dir": -1,  # 1 of 2 agree -> 50
    })
    f = factor_breakdown(row, side=1)
    assert f["trend"] == 100          # all 5 trend votes bullish
    assert f["momentum"] == 100       # macd+, rsi>50, stoch>0.5 all bullish (div neutral)
    assert f["mtf"] == 50             # htf_trend_dir agrees, htf_bos_dir disagrees
    assert all(0 <= v <= 100 for v in f.values())


def test_factor_alignment_flips_for_short():
    row = pd.Series({"trend_ema_cascade": 1, "trend_supertrend_dir": 1})
    assert factor_breakdown(row, side=1)["trend"] == 100
    assert factor_breakdown(row, side=-1)["trend"] == 0  # bullish features oppose a short


def test_factor_neutral_group_scores_zero():
    row = pd.Series({"pa_pin_bar": 0, "pa_engulfing": 0, "pa_breakout_candle": 0})
    assert factor_breakdown(row, side=1)["price_action"] == 0


def test_market_safety_keys():
    assert market_safety(pd.Series({"regime_code": 2})) == "danger"
    assert market_safety(pd.Series({"regime_code": 0, "regime_atr_z": 1.5})) == "caution"
    assert market_safety(pd.Series({"regime_code": 0, "regime_atr_z": 0.0, "regime_vol_compression": 1.0})) == "safe"


def test_regime_strategy_switch():
    assert select_primary_kind(1) == "trend"        # trending -> trend-follow
    assert select_primary_kind(0) == "sweep"        # ranging -> mean-revert
    assert select_primary_kind(2) == "stand_down"   # high-vol/news -> stand down
    assert select_primary_kind(9, default="breakout") == "breakout"
