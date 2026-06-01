"""Unit tests for Heikin Ashi indicators and thaal_ha_atr primary rule.

Tests cover:
  - Correct HA OHLC computation
  - No-shadow momentum candle detection
  - ATR band computation
  - Freeze (no-repaint) test: truncated vs full series must match on overlapping bars
  - thaal_ha_atr primary rule fires correctly
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from backend.labeling.primary import _thaal_ha_atr_side, primary_events
from backend.utils.indicators import (
    ha_atr_bands,
    ha_no_shadow,
    heikin_ashi,
)
from tests.conftest import make_canonical_bars


def _simple_bars() -> pd.DataFrame:
    """A tiny hand-crafted fixture for verifying HA formulas."""
    return pd.DataFrame({
        "time_utc": pd.date_range("2024-01-01", periods=5, freq="1h", tz="UTC"),
        "open": [100.0, 102.0, 104.0, 103.0, 105.0],
        "high": [102.0, 105.0, 106.0, 105.0, 108.0],
        "low": [99.0, 101.0, 103.0, 101.0, 104.0],
        "close": [101.0, 104.0, 105.0, 102.0, 107.0],
        "tick_volume": [100] * 5,
        "spread_points": [20] * 5,
        "real_volume": [0] * 5,
    })


class TestHeikinAshiComputation:
    """Test correct HA OHLC values."""

    def test_ha_close_formula(self):
        bars = _simple_bars()
        ha = heikin_ashi(bars)
        expected_close = (bars["open"] + bars["high"] + bars["low"] + bars["close"]) / 4
        np.testing.assert_allclose(ha["ha_close"], expected_close)

    def test_ha_open_recursive(self):
        bars = _simple_bars()
        ha = heikin_ashi(bars)
        expected_open_0 = (bars["open"].iloc[0] + bars["close"].iloc[0]) / 2
        assert ha["ha_open"].iloc[0] == pytest.approx(expected_open_0)
        for t in range(1, len(bars)):
            expected = (ha["ha_open"].iloc[t - 1] + ha["ha_close"].iloc[t - 1]) / 2
            assert ha["ha_open"].iloc[t] == pytest.approx(expected), f"bar {t}"

    def test_ha_high_low_bounds(self):
        bars = _simple_bars()
        ha = heikin_ashi(bars)
        for t in range(len(bars)):
            assert ha["ha_high"].iloc[t] == max(
                bars["high"].iloc[t], ha["ha_open"].iloc[t], ha["ha_close"].iloc[t]
            )
            assert ha["ha_low"].iloc[t] == min(
                bars["low"].iloc[t], ha["ha_open"].iloc[t], ha["ha_close"].iloc[t]
            )


class TestHaNoShadow:
    """Test momentum candle (no shadow) detection."""

    def test_no_lower_shadow_green_candle(self):
        bars = pd.DataFrame({
            "time_utc": pd.date_range("2024-01-01", periods=20, freq="1h", tz="UTC"),
            "open": [100.0] * 20,
            "high": [105.0] * 20,
            "low": [100.0] * 20,
            "close": [104.0] * 20,
            "tick_volume": [100] * 20,
            "spread_points": [20] * 20,
            "real_volume": [0] * 20,
        })
        ha = heikin_ashi(bars)
        momentum = ha_no_shadow(bars, tolerance=0.01)
        for t in range(5, 20):
            ha_o = ha["ha_open"].iloc[t]
            ha_c = ha["ha_close"].iloc[t]
            ha_lo = ha["ha_low"].iloc[t]
            is_green = ha_c > ha_o
            lower_wick = ha_o - ha_lo
            candle_range = ha["ha_high"].iloc[t] - ha_lo
            if is_green and (lower_wick / candle_range) < 0.01:
                assert momentum["ha_no_lower_shadow"].iloc[t]
                assert momentum["ha_momentum_dir"].iloc[t] == 1

    def test_no_upper_shadow_red_candle(self):
        bars = pd.DataFrame({
            "time_utc": pd.date_range("2024-01-01", periods=20, freq="1h", tz="UTC"),
            "open": [104.0] * 20,
            "high": [104.0] * 20,
            "low": [99.0] * 20,
            "close": [100.0] * 20,
            "tick_volume": [100] * 20,
            "spread_points": [20] * 20,
            "real_volume": [0] * 20,
        })
        ha = heikin_ashi(bars)
        momentum = ha_no_shadow(bars, tolerance=0.01)
        for t in range(5, 20):
            ha_o = ha["ha_open"].iloc[t]
            ha_c = ha["ha_close"].iloc[t]
            ha_h = ha["ha_high"].iloc[t]
            is_red = ha_c < ha_o
            upper_wick = ha_h - ha_o
            candle_range = ha_h - ha["ha_low"].iloc[t]
            if is_red and (upper_wick / candle_range) < 0.01:
                assert momentum["ha_no_upper_shadow"].iloc[t]
                assert momentum["ha_momentum_dir"].iloc[t] == -1


class TestHaAtrBands:
    """Test ATR band computation."""

    def test_bands_warmup(self):
        bars = make_canonical_bars(n=50, seed=1)
        bands = ha_atr_bands(bars, atr_period=10, multiplier=3.0)
        assert bands["ha_upper"].isna()[:9].all()
        assert bands["ha_lower"].isna()[:9].all()
        assert np.isfinite(bands["ha_upper"].iloc[10])
        assert np.isfinite(bands["ha_lower"].iloc[10])

    def test_band_direction_values(self):
        bars = make_canonical_bars(n=100, seed=2)
        bands = ha_atr_bands(bars, atr_period=10, multiplier=3.0)
        dirs = bands["ha_band_dir"].to_numpy()
        valid = dirs[np.isfinite(bands["ha_upper"])]
        assert set(np.unique(valid)).issubset({-1.0, 0.0, 1.0})

    def test_upper_above_lower(self):
        bars = make_canonical_bars(n=100, seed=3)
        bands = ha_atr_bands(bars, atr_period=10, multiplier=3.0)
        valid = np.isfinite(bands["ha_upper"]) & np.isfinite(bands["ha_lower"])
        assert (bands["ha_upper"][valid] > bands["ha_lower"][valid]).all()


class TestFreezeNoRepaint:
    """Freeze test: values at bar t must not change when future bars are appended."""

    def test_ha_freeze(self):
        bars = make_canonical_bars(n=200, seed=10)
        full = heikin_ashi(bars)
        trunc = heikin_ashi(bars.iloc[:150].reset_index(drop=True))
        for col in ["ha_open", "ha_high", "ha_low", "ha_close"]:
            np.testing.assert_allclose(
                full[col].iloc[50:150].to_numpy(),
                trunc[col].iloc[50:150].to_numpy(),
                err_msg=f"{col} repainted",
            )

    def test_ha_bands_freeze(self):
        bars = make_canonical_bars(n=200, seed=11)
        full = ha_atr_bands(bars, atr_period=10, multiplier=3.0)
        trunc = ha_atr_bands(bars.iloc[:150].reset_index(drop=True), atr_period=10, multiplier=3.0)
        for col in ["ha_upper", "ha_lower", "ha_band_dir", "ha_band_line"]:
            np.testing.assert_allclose(
                full[col].iloc[50:150].to_numpy(),
                trunc[col].iloc[50:150].to_numpy(),
                equal_nan=True,
                err_msg=f"{col} repainted",
            )

    def test_ha_no_shadow_freeze(self):
        bars = make_canonical_bars(n=200, seed=12)
        full = ha_no_shadow(bars)
        trunc = ha_no_shadow(bars.iloc[:150].reset_index(drop=True))
        for col in ["ha_no_lower_shadow", "ha_no_upper_shadow", "ha_momentum_dir"]:
            np.testing.assert_array_equal(
                full[col].iloc[50:150].to_numpy(),
                trunc[col].iloc[50:150].to_numpy(),
                err_msg=f"{col} repainted",
            )


class TestThaalHaAtrPrimary:
    """Test thaal_ha_atr primary rule."""

    def test_side_returns_valid_values(self):
        bars = make_canonical_bars(n=100, seed=20)
        sides = [_thaal_ha_atr_side(bars, i) for i in range(len(bars))]
        assert all(s in (-1, 0, 1) for s in sides)

    def test_warmup_returns_zero(self):
        bars = make_canonical_bars(n=50, seed=21)
        for i in range(10):
            assert _thaal_ha_atr_side(bars, i, atr_period=10) == 0

    def test_primary_events_returns_dataframe(self):
        bars = make_canonical_bars(n=200, seed=22)
        feats = pd.DataFrame(index=bars.index)
        ev = primary_events(bars, feats, kind="thaal_ha_atr", cooldown=3)
        assert isinstance(ev, pd.DataFrame)
        if not ev.empty:
            assert "entry_idx" in ev.columns
            assert "side" in ev.columns
            assert ev["side"].isin([-1, 1]).all()

    def test_cooldown_respected(self):
        bars = make_canonical_bars(n=500, seed=23)
        feats = pd.DataFrame(index=bars.index)
        ev = primary_events(bars, feats, kind="thaal_ha_atr", cooldown=5)
        if len(ev) > 1:
            diffs = ev["entry_idx"].diff().dropna()
            assert (diffs >= 5).all(), "cooldown not respected"

    def test_thaal_freeze_no_repaint(self):
        bars = make_canonical_bars(n=300, seed=24)
        full_sides = [_thaal_ha_atr_side(bars, i) for i in range(len(bars))]
        trunc = bars.iloc[:200].reset_index(drop=True)
        trunc_sides = [_thaal_ha_atr_side(trunc, i) for i in range(len(trunc))]
        np.testing.assert_array_equal(
            full_sides[50:200],
            trunc_sides[50:200],
            err_msg="thaal_ha_atr signal repainted",
        )
