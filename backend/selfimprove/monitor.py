"""Self-improvement loop: resolve emitted-signal outcomes and monitor calibration drift.

Every emitted actionable signal is resolved against later bars (TP1 / SL / expiry),
and the DISPLAYED confidence is compared to the REALIZED win rate. If live hit-rate
diverges from displayed confidence (calibration drift / regime change) we ALERT and
recommend recalibration — never let it silently degrade (calibration-check Step 4).
Retraining/recalibration reuse the purged/embargo protocol via train_meta_model.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from backend.labeling.triple_barrier import first_touch
from backend.validation.metrics import expected_calibration_error, reliability_curve


def resolve_signal_outcome(bars: pd.DataFrame, sig: dict, *, max_hold: int = 24) -> dict | None:
    """Resolve a logged actionable signal against later bars. Returns outcome dict or None."""
    if sig.get("direction") not in {"LONG", "SHORT"}:
        return None
    idx = pd.DatetimeIndex(pd.to_datetime(bars["time_utc"], utc=True))
    dec = pd.Timestamp(sig["decision_bar"])
    if dec.tzinfo is None:
        dec = dec.tz_localize("UTC")
    pos = int(idx.get_indexer([dec])[0])
    if pos == -1:
        return None
    ei = pos
    side = 1 if sig["direction"] == "LONG" else -1
    high = bars["high"].to_numpy(float)
    low = bars["low"].to_numpy(float)
    close = bars["close"].to_numpy(float)
    n = len(bars)
    scan_end = min(ei + max_hold, n - 1)
    if ei + 1 > scan_end:
        return None
    tp1, sl = float(sig["tp1"]), float(sig["sl"])
    touch = first_touch(high, low, ei + 1, scan_end, side, tp1, sl, "sl_first")
    if touch is None:
        outcome, exit_price = "expiry", close[scan_end]
    else:
        _, outcome, exit_price, _ = touch
    win = int(outcome == "tp")
    risk = abs(close[ei] - sl)
    realized_r = ((exit_price - close[ei]) * side) / risk if risk > 0 else float("nan")
    return {
        "confidence": int(sig.get("confidence", 0)),
        "outcome": outcome,
        "win": win,
        "realized_R": float(realized_r),
        "resolved": True,
    }


def live_calibration(resolved: list[dict], *, n_bins: int = 10, drift_thresh: float = 0.1) -> dict:
    """Compare displayed confidence to realized win rate over resolved signals."""
    actionable = [r for r in resolved if r.get("outcome") in {"tp", "sl", "expiry"}]
    if len(actionable) < 10:
        return {"n": len(actionable), "status": "INSUFFICIENT_DATA"}
    p = np.array([r["confidence"] / 100.0 for r in actionable])
    y = np.array([r["win"] for r in actionable])
    ece = expected_calibration_error(y, p, n_bins)
    rc = reliability_curve(y, p, n_bins)
    drift = bool(ece > drift_thresh)
    return {
        "n": int(len(actionable)),
        "displayed_mean": float(p.mean()),
        "realized_win_rate": float(y.mean()),
        "ece": float(ece),
        "drift_alert": drift,
        "status": "DRIFT_ALERT_RECALIBRATE" if drift else "OK",
        "reliability": rc.to_dict(orient="records"),
    }
