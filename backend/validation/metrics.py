"""Classification + calibration metrics. The reliability curve and Brier score are
the instruments that decide whether a displayed confidence is honest."""

from __future__ import annotations

import numpy as np
import pandas as pd


def brier_score(y: np.ndarray, p: np.ndarray) -> float:
    y = np.asarray(y, float)
    p = np.asarray(p, float)
    return float(np.mean((p - y) ** 2))


def reliability_curve(y: np.ndarray, p: np.ndarray, n_bins: int = 10) -> pd.DataFrame:
    """Bin predicted prob into n_bins; return per-bin mean predicted vs empirical freq."""
    y = np.asarray(y, float)
    p = np.asarray(p, float)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    idx = np.clip(np.digitize(p, edges[1:-1]), 0, n_bins - 1)
    rows = []
    for b in range(n_bins):
        m = idx == b
        if m.sum() == 0:
            continue
        rows.append({
            "bin": b,
            "p_mean": float(p[m].mean()),
            "empirical": float(y[m].mean()),
            "count": int(m.sum()),
        })
    return pd.DataFrame(rows)


def expected_calibration_error(y: np.ndarray, p: np.ndarray, n_bins: int = 10) -> float:
    rc = reliability_curve(y, p, n_bins)
    if rc.empty:
        return float("nan")
    w = rc["count"] / rc["count"].sum()
    return float((w * (rc["p_mean"] - rc["empirical"]).abs()).sum())


def auc(y: np.ndarray, p: np.ndarray) -> float:
    from sklearn.metrics import roc_auc_score
    y = np.asarray(y, int)
    if len(np.unique(y)) < 2:
        return float("nan")
    return float(roc_auc_score(y, p))


def calibration_report(y: np.ndarray, p: np.ndarray, n_bins: int = 10) -> dict:
    return {
        "brier": brier_score(y, p),
        "ece": expected_calibration_error(y, p, n_bins),
        "auc": auc(y, p),
        "base_rate": float(np.mean(y)),
        "n": int(len(y)),
        "reliability": reliability_curve(y, p, n_bins).to_dict(orient="records"),
    }
