"""Fractional differentiation (López de Prado).

Makes a price series stationary while retaining memory, unlike integer differencing
(returns) which discards it. Fixed-width window variant: weights below a threshold
are dropped, giving a constant-width causal kernel applied with past data only.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def frac_diff_weights(d: float, threshold: float = 1e-4, max_width: int = 1000) -> np.ndarray:
    """Binomial weights for fractional differencing order ``d`` (fixed-width)."""
    w = [1.0]
    k = 1
    while k < max_width:
        w_ = -w[-1] * (d - k + 1) / k
        if abs(w_) < threshold:
            break
        w.append(w_)
        k += 1
    return np.array(w[::-1])  # oldest-first for convolution with a trailing window


def frac_diff(series: pd.Series, d: float = 0.4, threshold: float = 1e-4) -> pd.Series:
    """Fractionally difference a series. Value at t uses only bars <= t (causal).

    The first ``len(weights)-1`` outputs are NaN (insufficient history).
    """
    w = frac_diff_weights(d, threshold)
    width = len(w)
    x = series.to_numpy(dtype=float)
    out = np.full(len(x), np.nan)
    for i in range(width - 1, len(x)):
        window = x[i - width + 1 : i + 1]
        if np.isnan(window).any():
            continue
        out[i] = float(np.dot(w, window))
    return pd.Series(out, index=series.index)
