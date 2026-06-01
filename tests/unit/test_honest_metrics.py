"""Honest display metrics (Phase 8): the breakeven win rate is pure R:R geometry (always
truthful), the model-implied E[R] is None unless there is a usable probability AND R:R, and
the session key reflects the bar's causal session flags. These feed the UI's honest panel —
never the model."""

from __future__ import annotations

import pandas as pd

from backend.engine.honest import breakeven_win_rate, expected_r, session_of


def test_breakeven_win_rate_is_pure_geometry():
    assert breakeven_win_rate(1.0) == 0.5           # 1:1 -> need 50%
    assert breakeven_win_rate(2.0) == 1.0 / 3.0     # 2:1 -> need 33.3%
    assert abs(breakeven_win_rate(3.0) - 0.25) < 1e-9
    assert breakeven_win_rate(0) is None and breakeven_win_rate(None) is None


def test_expected_r_needs_probability_and_rr():
    # at exactly breakeven prob, E[R] == 0
    assert abs(expected_r(33.333333, 2.0)) < 1e-3
    # above breakeven -> positive; below -> negative
    assert expected_r(50, 2.0) > 0
    assert expected_r(20, 2.0) < 0
    # no usable probability / no R:R -> None (UI shows "—", not a misleading -1R)
    assert expected_r(0, 2.0) is None
    assert expected_r(None, 2.0) is None
    assert expected_r(50, 0) is None


def test_session_of_picks_overlap_first_then_others():
    assert session_of(pd.Series({"session_overlap": 1, "session_london": 1})) == "overlap"
    assert session_of(pd.Series({"session_london": 1})) == "london"
    assert session_of(pd.Series({"session_newyork": 1})) == "newyork"
    assert session_of(pd.Series({"session_asia": 1})) == "asia"
    assert session_of(pd.Series({})) == "none"
    assert session_of(pd.Series({"session_london": 0})) == "none"
