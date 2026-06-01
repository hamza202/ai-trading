"""Probability calibration. The displayed confidence is ALWAYS the calibrated value.

A base classifier's raw probabilities are not calibrated; we fit an isotonic (or
sigmoid/Platt) map on a held-out CALIBRATION fold and apply it to test/live. See the
`calibration-check` skill — no confidence is shown without passing reliability + Brier.
"""

from __future__ import annotations

import numpy as np


class Calibrator:
    def __init__(self, method: str = "isotonic"):
        self.method = method
        self._cal = None

    def fit(self, p_raw: np.ndarray, y: np.ndarray) -> Calibrator:
        p_raw = np.asarray(p_raw, float)
        y = np.asarray(y, float)
        if self.method == "isotonic":
            from sklearn.isotonic import IsotonicRegression

            self._cal = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
            self._cal.fit(p_raw, y)
        elif self.method == "sigmoid":
            from sklearn.linear_model import LogisticRegression

            self._cal = LogisticRegression()
            self._cal.fit(p_raw.reshape(-1, 1), y.astype(int))
        else:
            raise ValueError(f"unknown calibration method {self.method!r}")
        return self

    def transform(self, p_raw: np.ndarray) -> np.ndarray:
        p_raw = np.asarray(p_raw, float)
        if self._cal is None:
            raise RuntimeError("Calibrator not fitted")
        if self.method == "isotonic":
            return np.clip(self._cal.predict(p_raw), 0.0, 1.0)
        return self._cal.predict_proba(p_raw.reshape(-1, 1))[:, 1]


def proba(estimator, X) -> np.ndarray:
    """Positive-class probability from any fitted sklearn-style estimator."""
    return estimator.predict_proba(X)[:, 1]
