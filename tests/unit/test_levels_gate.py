"""Adaptive SL/TP may only deploy if they beat fixed-ATR in >=2/3 walk-forward folds AND
on the final holdout (Phase 4). A single lucky holdout is NOT enough — we measured a 5m
case that won one holdout but only 2/4 folds. This pins that rule so a regime fluke cannot
reach the live decision engine."""

from __future__ import annotations

import pytest

from backend.models.levels import (
    AdaptiveLevelsNotRobust, assert_levels_robust, levels_wf_verdict,
)


def test_robust_when_two_of_three_folds_and_holdout_win():
    v = levels_wf_verdict(fold_ai_nets=[5.0, -2.0, 8.0], fold_fixed_nets=[1.0, 1.0, 1.0],
                          holdout_ai_net=10.0, holdout_fixed_net=4.0)
    assert v.wins == 2 and v.folds == 3 and v.robust
    assert_levels_robust(v)  # does not raise


def test_not_robust_when_holdout_fails_even_if_folds_pass():
    v = levels_wf_verdict(fold_ai_nets=[5.0, 6.0, 8.0], fold_fixed_nets=[1.0, 1.0, 1.0],
                          holdout_ai_net=-3.0, holdout_fixed_net=4.0)
    assert not v.robust
    with pytest.raises(AdaptiveLevelsNotRobust):
        assert_levels_robust(v)


def test_not_robust_when_only_one_of_four_folds_win():
    # the exact failure we measured: looks fine on holdout, fragile across folds
    v = levels_wf_verdict(fold_ai_nets=[9.0, -1.0, -2.0, -1.0], fold_fixed_nets=[1.0, 1.0, 1.0, 1.0],
                          holdout_ai_net=48.0, holdout_fixed_net=2.0)
    assert v.wins == 1 and v.frac < 2 / 3 and not v.robust
    with pytest.raises(AdaptiveLevelsNotRobust):
        assert_levels_robust(v)


def test_not_robust_with_too_few_folds():
    v = levels_wf_verdict(fold_ai_nets=[9.0, 8.0], fold_fixed_nets=[1.0, 1.0],
                          holdout_ai_net=10.0, holdout_fixed_net=2.0)
    assert v.folds < 3 and not v.robust


def test_a_fold_win_requires_both_beating_fixed_and_being_positive():
    # AI beats fixed but is itself negative -> NOT a winning fold
    v = levels_wf_verdict(fold_ai_nets=[-1.0, -1.0, -1.0], fold_fixed_nets=[-5.0, -5.0, -5.0],
                          holdout_ai_net=10.0, holdout_fixed_net=2.0)
    assert v.wins == 0 and not v.robust
