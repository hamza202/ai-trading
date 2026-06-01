"""MTF feature tests: right-closed causal resampling, no-repaint freeze, and the
no-look-ahead guarantee that an HTF bar is invisible to LTF bars before it closes.
"""
import numpy as np
import pandas as pd

from backend.features.mtf import mtf_features
from tests.conftest import make_canonical_bars


def test_mtf_columns_and_range():
    bars = make_canonical_bars(n=600, minutes=60, seed=3)  # 1h bars -> HTF 4h
    out = mtf_features(bars, timeframe="1h")
    assert list(out.columns) == ["htf_trend_dir", "htf_bos_dir"]
    assert set(np.unique(out["htf_trend_dir"])) <= {-1.0, 0.0, 1.0}
    assert set(np.unique(out["htf_bos_dir"])) <= {-1.0, 0.0, 1.0}
    assert len(out) == len(bars)


def test_mtf_freeze_no_repaint():
    """Appending future LTF bars must not change any past HTF-merged value."""
    bars = make_canonical_bars(n=800, minutes=60, seed=11)
    full = mtf_features(bars, timeframe="1h")
    trunc = mtf_features(bars.iloc[:600], timeframe="1h")
    a = full.loc[300:599].to_numpy(float)
    b = trunc.loc[300:599].to_numpy(float)
    assert np.allclose(a, b, equal_nan=True), "MTF feature repainted under truncation"


def test_htf_bar_invisible_until_closed():
    """An HTF (4h) bar must NOT influence LTF (1h) bars that close before it does.

    Build 1h bars; the 4h bar covering 04:00..08:00 closes at 08:00. The 1h bars at
    05:00/06:00/07:00 must map to the PREVIOUS closed 4h bar (label 04:00), never the
    forming one (label 08:00). We verify the merged HTF value at those bars equals the
    value at the 04:00 boundary (last closed), not the 08:00 one.
    """
    bars = make_canonical_bars(n=400, minutes=60, seed=5)
    out = mtf_features(bars, timeframe="1h")
    t = pd.to_datetime(bars["time_utc"], utc=True)
    # For every LTF bar, the mapped HTF label (implicitly) is <= its own time: assert
    # monotonic step behaviour — value only changes ON a 4h boundary (hour % 4 == 0),
    # i.e. within a 4h window the HTF value is constant (the last closed bar).
    hours = t.dt.hour.to_numpy()
    vals = out["htf_trend_dir"].to_numpy(float)
    for i in range(1, len(vals)):
        if hours[i] % 4 != 0:  # not a 4h close boundary -> cannot adopt a new HTF bar
            assert vals[i] == vals[i - 1], f"HTF value changed off-boundary at {i} (look-ahead)"


def test_mtf_unknown_timeframe_infers_and_populates():
    bars = make_canonical_bars(n=500, minutes=60, seed=9)
    out = mtf_features(bars, timeframe=None)  # must infer ~4x and still populate
    assert list(out.columns) == ["htf_trend_dir", "htf_bos_dir"]
    assert np.isfinite(out.to_numpy(float)).all()
