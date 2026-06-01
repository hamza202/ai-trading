import numpy as np

from backend.labeling.uniqueness import (
    average_uniqueness,
    num_concurrent_events,
    uniqueness_weights,
)


def test_non_overlapping_full_uniqueness():
    # events [0,1] and [2,3] never overlap -> uniqueness 1.0 each
    u = average_uniqueness(4, np.array([0, 2]), np.array([1, 3]))
    assert np.allclose(u, [1.0, 1.0])


def test_full_overlap_halves_uniqueness():
    # two identical spans [0,3] -> concurrency 2 everywhere -> uniqueness 0.5
    u = average_uniqueness(4, np.array([0, 0]), np.array([3, 3]))
    assert np.allclose(u, [0.5, 0.5])


def test_concurrency_counts():
    c = num_concurrent_events(5, np.array([0, 1]), np.array([2, 4]))
    # bar0:1, bar1:2, bar2:2, bar3:1, bar4:1
    assert list(c) == [1.0, 2.0, 2.0, 1.0, 1.0]


def test_weights_normalize_to_count():
    w = uniqueness_weights(4, np.array([0, 0]), np.array([3, 3]))
    assert np.isclose(w.sum(), 2.0)  # n events
