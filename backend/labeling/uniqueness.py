"""Sample-uniqueness weights for overlapping triple-barrier labels (López de Prado).

Overlapping label windows share information, so the samples are NOT IID. Weighting
each label by its average uniqueness (the inverse of how many labels are concurrently
active over its life) prevents overlapping outcomes from double-counting when a model
is trained. Purely a function of event spans — no look-ahead.
"""

from __future__ import annotations

import numpy as np


def num_concurrent_events(n_bars: int, entry_idx: np.ndarray, exit_idx: np.ndarray) -> np.ndarray:
    """For each bar, how many label spans [entry, exit] are active over it."""
    count = np.zeros(n_bars, dtype=float)
    for e, x in zip(entry_idx, exit_idx, strict=True):
        count[int(e) : int(x) + 1] += 1.0
    return count


def average_uniqueness(
    n_bars: int, entry_idx: np.ndarray, exit_idx: np.ndarray
) -> np.ndarray:
    """Average uniqueness per event = mean over its span of 1 / concurrency."""
    count = num_concurrent_events(n_bars, entry_idx, exit_idx)
    inv = np.divide(1.0, count, out=np.zeros_like(count), where=count > 0)
    out = np.zeros(len(entry_idx), dtype=float)
    for k, (e, x) in enumerate(zip(entry_idx, exit_idx, strict=True)):
        seg = inv[int(e) : int(x) + 1]
        out[k] = seg.mean() if seg.size else 0.0
    return out


def uniqueness_weights(
    n_bars: int,
    entry_idx: np.ndarray,
    exit_idx: np.ndarray,
    *,
    returns: np.ndarray | None = None,
    normalize: bool = True,
) -> np.ndarray:
    """Sample weights from average uniqueness, optionally scaled by |return|.

    If ``normalize``, weights sum to the number of events (so they average to 1).
    """
    w = average_uniqueness(n_bars, entry_idx, exit_idx)
    if returns is not None:
        w = w * np.abs(np.asarray(returns, dtype=float))
    if normalize and w.sum() > 0:
        w = w * (len(w) / w.sum())
    return w
