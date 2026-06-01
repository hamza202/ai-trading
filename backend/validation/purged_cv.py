"""Purged K-Fold with embargo (López de Prado).

Standard K-Fold is INVALID with overlapping triple-barrier labels: a training
sample whose label window overlaps a test sample leaks the test outcome. We:
  1. purge any training sample whose [t_entry, t_touch] overlaps the test fold's
     time span, and
  2. embargo a buffer of samples immediately AFTER each test fold.

Inputs must be sorted by t_entry ascending.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def purged_kfold_splits(
    t_entry: np.ndarray,
    t_touch: np.ndarray,
    *,
    n_splits: int = 5,
    embargo_frac: float = 0.01,
) -> list[tuple[np.ndarray, np.ndarray]]:
    t_entry = pd.to_datetime(pd.Series(t_entry), utc=True).to_numpy()
    t_touch = pd.to_datetime(pd.Series(t_touch), utc=True).to_numpy()
    n = len(t_entry)
    te_ns = pd.to_datetime(pd.Series(t_entry), utc=True).astype("int64").to_numpy()
    if not (np.diff(te_ns) >= 0).all():
        raise ValueError("samples must be sorted by t_entry ascending")

    indices = np.arange(n)
    folds = np.array_split(indices, n_splits)
    embargo = int(n * embargo_frac)
    splits = []
    for fold in folds:
        if len(fold) == 0:
            continue
        test_idx = fold
        t0 = t_entry[test_idx[0]]
        t1 = t_touch[test_idx].max()
        # purge: drop train samples whose label span overlaps the test time span
        overlap = (t_entry <= t1) & (t_touch >= t0)
        train_mask = ~overlap
        # embargo: drop train samples just after the test fold
        if embargo > 0:
            lo = test_idx[-1] + 1
            hi = min(n, lo + embargo)
            train_mask[lo:hi] = False
        train_mask[test_idx] = False
        train_idx = indices[train_mask]
        splits.append((train_idx, test_idx))
    return splits


def time_splits_with_embargo(
    n: int, *, fracs: tuple[float, float, float] = (0.6, 0.2, 0.2), embargo: int = 50
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Contiguous time-ordered train/calibration/test splits with embargo gaps between.

    Returns (train_idx, calib_idx, test_idx). Assumes rows sorted by t_entry.
    """
    n_train = int(n * fracs[0])
    n_calib = int(n * fracs[1])
    train = np.arange(0, n_train)
    calib = np.arange(n_train + embargo, n_train + embargo + n_calib)
    test = np.arange(n_train + n_calib + 2 * embargo, n)
    return train, calib[calib < n], test[test < n]
