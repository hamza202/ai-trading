
import pandas as pd

from backend.engine.decide import _location_rejections, decide
from backend.engine.gating import GateConfig, gate
from backend.engine.levels import build_levels
from backend.engine.models import no_repaint_hash
from tests.conftest import make_canonical_bars


def test_levels_long_ordering():
    lv = build_levels(side=1, close=100.0, atr=2.0, sl_atr_mult=1.0, tp_atr_mult=1.5)
    assert lv.sl < 100.0 < lv.tp1 < lv.tp2
    assert lv.rr_tp1 > 0 and lv.rr_tp2 > lv.rr_tp1


def test_levels_at_atr_multiples():
    # Pure ATR-multiple levels (no structural inflation): SL = sl_mult*ATR away,
    # TP2 = tp_mult*ATR away, TP1 the half-way de-risk target.
    lv = build_levels(side=1, close=100.0, atr=2.0, sl_atr_mult=1.0, tp_atr_mult=1.5)
    assert lv.sl == 100.0 - 1.0 * 2.0          # 98.0
    assert lv.tp2 == 100.0 + 1.5 * 2.0         # 103.0
    assert lv.tp1 == 100.0 + 0.5 * 1.5 * 2.0   # 101.5
    # Short mirrors long.
    lvs = build_levels(side=-1, close=100.0, atr=2.0, sl_atr_mult=1.0, tp_atr_mult=1.5)
    assert lvs.sl > 100.0 > lvs.tp1 > lvs.tp2


def test_gate_blocks_low_confidence():
    rej = gate(confidence=40, rr_tp1=2.0, regime_code=0, trend_dir=1, side=1, cfg=GateConfig(min_confidence=60))
    assert "low_confidence" in rej


def test_gate_blocks_unsafe_market_conditions():
    rej = gate(
        confidence=90, rr_tp1=2.0, regime_code=0, trend_dir=1, side=1,
        cfg=GateConfig(min_confidence=60), market_safety="caution",
    )
    assert "market_not_safe" in rej


def test_location_gate_blocks_buying_far_above_support():
    row = pd.Series({"struct_dist_swing_low": 3.0, "mom_rsi": 58.0})
    rejects = _location_rejections(row, side=1, stop_distance_atr=1.0, cfg=GateConfig())
    assert "bad_trade_location" in rejects


def test_location_gate_blocks_selling_far_below_resistance():
    row = pd.Series({"struct_dist_swing_high": 3.0, "mom_rsi": 42.0})
    rejects = _location_rejections(row, side=-1, stop_distance_atr=1.0, cfg=GateConfig())
    assert "bad_trade_location" in rejects


def test_location_gate_blocks_tight_stop():
    row = pd.Series({"struct_dist_swing_low": 0.5, "mom_rsi": 50.0})
    rejects = _location_rejections(row, side=1, stop_distance_atr=0.2, cfg=GateConfig())
    assert "stop_too_tight" in rejects


def test_no_repaint_hash_is_causal():
    bars = make_canonical_bars(n=200)
    k = 150
    h_full = no_repaint_hash(bars, k)
    h_trunc = no_repaint_hash(bars.iloc[: k + 5].reset_index(drop=True), k)
    assert h_full == h_trunc  # appending future bars must not change a past bar's hash


def test_decide_returns_signal_without_model():
    bars = make_canonical_bars(n=400, seed=2)
    sig = decide(bars, None, "XAUUSD.s", timeframe="1h", primary_kind="breakout")
    assert sig.symbol == "XAUUSD.s"
    assert sig.direction in {"LONG", "SHORT", "NO_TRADE"}
    assert sig.confidence == 0  # no model -> 0 confidence -> gated to NO_TRADE if it fired
    assert len(sig.no_repaint_hash) == 32
    assert sig.decision_bar == sig.generated_at


class _StubBundle:
    feature_columns: list[str] = []

    def predict_confidence(self, X):
        return [0.95]


def test_decide_fires_on_breakout_at_last_bar():
    """Regression for the dead-live-path bug: a breakout AT the last bar must fire."""
    bars = make_canonical_bars(n=80, seed=4)
    last = bars.index[-1]
    breakout = float(bars["high"].iloc[-21:-1].max()) + 5.0
    bars.loc[last, "close"] = breakout
    bars.loc[last, "high"] = breakout + 1.0
    sig = decide(
        bars, _StubBundle(), "XAUUSD.s", timeframe="1h", primary_kind="breakout",
        gate_cfg=GateConfig(
            min_confidence=60,
            require_htf_align=False,
            block_high_vol_news=False,
            block_market_safety_caution=False,
            max_entry_from_anchor_atr=99.0,
            max_long_rsi=100.0,
        ),
    )
    assert sig.direction == "LONG"
    assert sig.confidence == 95
    assert sig.status == "VALID"
    assert sig.entry_zone is not None and sig.tp1 is not None and sig.sl is not None


def test_decide_no_trade_status_when_gated():
    bars = make_canonical_bars(n=400, seed=2)
    sig = decide(bars, None, "XAUUSD.s", timeframe="1h", primary_kind="breakout")
    if sig.direction == "NO_TRADE":
        assert sig.status == "NO_TRADE"


def test_structural_stop_uses_wider_buffer_for_5m_noise():
    # With swing-low distance = 1 ATR, long structural stop = close-1ATR-0.3ATR.
    from backend.engine.decide import _structural_levels

    row = pd.Series({"struct_dist_swing_low": 1.0, "struct_dist_swing_high": 2.0})
    close = 100.0
    atr = 2.0
    targets, stop = _structural_levels(row, close, atr, side=1)
    assert len(targets) >= 1
    assert stop == 100.0 - 1.0 * 2.0 - 0.3 * 2.0
