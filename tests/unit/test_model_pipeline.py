import numpy as np
import pandas as pd

from backend.models.calibrate import Calibrator
from backend.models.pipeline import make_estimator
from backend.validation.metrics import brier_score, calibration_report
from backend.validation.purged_cv import purged_kfold_splits, time_splits_with_embargo


def test_purged_kfold_purges_overlap():
    # 10 samples, each label spans 2 bars; folds must exclude overlapping train rows.
    t_entry = pd.date_range("2024-01-01", periods=10, freq="1h", tz="UTC").to_numpy()
    t_touch = (pd.to_datetime(t_entry) + pd.Timedelta("2h")).to_numpy()
    splits = purged_kfold_splits(t_entry, t_touch, n_splits=5, embargo_frac=0.0)
    for tr, te in splits:
        assert set(tr).isdisjoint(set(te))
        # no training sample's span may overlap the test span
        t0 = pd.to_datetime(t_entry[te[0]])
        t1 = pd.to_datetime(t_touch[te]).max()
        for i in tr:
            assert not (pd.to_datetime(t_entry[i]) <= t1 and pd.to_datetime(t_touch[i]) >= t0)


def test_time_splits_ordered_and_embargoed():
    tr, ca, te = time_splits_with_embargo(1000, embargo=50)
    assert tr.max() < ca.min() and ca.max() < te.min()
    assert ca.min() - tr.max() > 1  # embargo gap


def test_calibrator_monotone_and_bounded():
    rng = np.random.default_rng(0)
    p = rng.uniform(size=2000)
    y = (rng.uniform(size=2000) < p).astype(int)  # already ~calibrated
    cal = Calibrator("isotonic").fit(p, y)
    out = cal.transform(np.array([0.0, 0.3, 0.6, 1.0]))
    assert (out >= 0).all() and (out <= 1).all()
    assert out[0] <= out[-1]


def test_gbm_learns_separable_signal():
    rng = np.random.default_rng(1)
    n = 1500
    X = pd.DataFrame({f"f{i}": rng.normal(size=n) for i in range(5)})
    y = (X["f0"] + 0.5 * X["f1"] + rng.normal(scale=0.5, size=n) > 0).astype(int)
    est = make_estimator("gbm")
    est.fit(X.iloc[:1000], y[:1000])
    p = est.predict_proba(X.iloc[1000:])[:, 1]
    rep = calibration_report(y[1000:], p)
    assert rep["auc"] > 0.7  # clearly learnable signal
    assert brier_score(y[1000:], p) < 0.25
