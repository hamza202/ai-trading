"""Build the meta-labeling training set.

For each primary event: triple-barrier outcome gives the meta-label (1 = the bet
won, i.e. TP first; 0 = SL or timed out), features at the ENTRY bar give X, and
sample-uniqueness weights downweight overlapping outcomes. Label columns and the
event spans (t_entry, t_touch) are carried for purged CV — never as features.
"""

from __future__ import annotations

import pandas as pd

from backend.features.registry import feature_columns
from backend.utils.indicators import atr

from .triple_barrier import BarrierConfig, structure_levels, triple_barrier_labels
from .uniqueness import uniqueness_weights


def build_training_set(
    bars: pd.DataFrame,
    feats: pd.DataFrame,
    events: pd.DataFrame,
    cfg: BarrierConfig,
    *,
    atr_lookback: int = 14,
    barrier_mode: str = "atr",
    rr: float = 2.0,
    swing_lookback: int = 20,
    buffer_atr: float = 0.3,
) -> pd.DataFrame:
    """Return one row per resolvable primary event with X + meta-label + weight + spans.

    ``barrier_mode='structure'`` places a DYNAMIC stop behind the recent swing (target =
    ``rr`` x risk) instead of fixed ATR multiples — used to test the structure-SL setups.
    """
    if events.empty:
        return pd.DataFrame()
    a = atr(bars, atr_lookback)
    entry_idx = events["entry_idx"].to_numpy(int)
    sides = events["side"].to_numpy(int)

    tp_lv = sl_lv = None
    if barrier_mode == "structure":
        tp_lv, sl_lv = structure_levels(bars, entry_idx, sides, a, swing_lookback=swing_lookback,
                                        buffer_atr=buffer_atr, rr=rr)
    elif barrier_mode == "event":
        # The strategy supplies its own measured SL/TP per event (e.g. ORB range levels).
        tp_lv = events["tp_level"].to_numpy(float)
        sl_lv = events["sl_level"].to_numpy(float)
    labels = triple_barrier_labels(bars, entry_idx, sides, cfg, atr_series=a,
                                   tp_levels=tp_lv, sl_levels=sl_lv)
    if labels.empty:
        return pd.DataFrame()

    cols = feature_columns()
    X = feats.iloc[labels["entry_idx"].to_numpy(int)][cols].reset_index(drop=True)

    w = uniqueness_weights(
        len(bars),
        labels["entry_idx"].to_numpy(int),
        labels["exit_idx"].to_numpy(int),
        returns=labels["ret"].to_numpy(float),
    )

    parts = [
        labels[["t_entry", "t_touch", "entry_idx", "exit_idx", "side",
                "meta_label", "ret", "realized_R", "outcome"]].reset_index(drop=True),
        pd.Series(w, name="sample_weight"),
    ]
    # Optional entry-zone columns (orb/crt/synth2 emit them; others don't). Carry them
    # through aligned to the labeled events so the decision engine / chart can show a zone,
    # not just a point — never used as a feature. Safe (absent) for point-entry strategies.
    zone_cols = [c for c in ("anchor_price", "entry_zone_low", "entry_zone_high") if c in events.columns]
    if zone_cols:
        ev_z = events[~events["entry_idx"].duplicated(keep="first")]
        zmap = ev_z.set_index("entry_idx")[zone_cols]
        z = zmap.reindex(labels["entry_idx"].to_numpy(int)).reset_index(drop=True)
        parts.append(z)
    parts.append(X)
    out = pd.concat(parts, axis=1)
    # Drop events whose features are warmup-NaN (rare after build_features sentinels).
    out = out.dropna(subset=cols).reset_index(drop=True)
    return out
