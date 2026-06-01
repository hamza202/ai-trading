import numpy as np

from backend.selfimprove.monitor import live_calibration, resolve_signal_outcome
from tests.unit.test_triple_barrier import _bars


def test_resolve_outcome_tp_win():
    bars = _bars([(100, 100, 100, 100), (101, 103, 100, 102), (102, 102, 101, 101)])
    sig = {"direction": "LONG", "decision_bar": str(bars["time_utc"].iloc[0]),
           "tp1": 102.0, "sl": 99.0, "confidence": 70}
    out = resolve_signal_outcome(bars, sig, max_hold=5)
    assert out["win"] == 1 and out["outcome"] == "tp"


def test_resolve_outcome_sl_loss():
    bars = _bars([(100, 100, 100, 100), (100, 100.5, 98, 99), (99, 99, 98, 98)])
    sig = {"direction": "LONG", "decision_bar": str(bars["time_utc"].iloc[0]),
           "tp1": 102.0, "sl": 99.0, "confidence": 70}
    out = resolve_signal_outcome(bars, sig, max_hold=5)
    assert out["win"] == 0 and out["outcome"] == "sl"


def test_live_calibration_detects_drift():
    # Displayed 90% confidence but only ~40% actually win -> drift alert.
    rng = np.random.default_rng(0)
    resolved = [{"confidence": 90, "outcome": "tp" if rng.uniform() < 0.4 else "sl",
                 "win": int(rng.uniform() < 0.4)} for _ in range(200)]
    rep = live_calibration(resolved)
    assert rep["drift_alert"] is True
    assert rep["status"] == "DRIFT_ALERT_RECALIBRATE"


def test_live_calibration_ok_when_matched():
    rng = np.random.default_rng(1)
    resolved = []
    for _ in range(400):
        c = rng.choice([30, 50, 70])
        win = int(rng.uniform() < c / 100)
        resolved.append({"confidence": int(c), "outcome": "tp" if win else "sl", "win": win})
    rep = live_calibration(resolved)
    assert rep["status"] == "OK"
