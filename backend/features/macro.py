"""Causal macro / economic-calendar features (the new-signal on-ramp).

Doctrine permits a news→feature extractor (never an LLM in the signal path). These
features use only the SCHEDULED time of high-impact events — which is public and known
in advance, so referencing the next event's time at bar ``t`` is NOT look-ahead (the
schedule is information available at ``t``). The released OUTCOME value is deliberately
NOT used here (it would need lagging to its release bar); only timing is used.

When no calendar is loaded the features return neutral sentinels (far-away event, not in
a window), so they are always present and stable — the model simply learns to ignore
them until real data is ingested via ``scripts/ingest_macro.py``. Freeze test in
tests/unit/test_macro_features.py: appending future PRICE bars never changes a past value.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from backend.data.external_store import ExternalStore

_MACRO_COLS = ["macro_mins_to_high", "macro_mins_since_high", "macro_in_window"]
_CAP = 1440.0  # minutes (1 day): "no relevant event nearby" sentinel


def macro_features(
    bars: pd.DataFrame,
    events: pd.DataFrame | None = None,
    *,
    window_min: float = 30.0,
    store_name: str = "calendar",
) -> pd.DataFrame:
    """Return causal macro features aligned 1:1 to ``bars``.

    ``events`` (optional): DataFrame[time_utc, impact] of scheduled events. If omitted,
    it is loaded from ``ExternalStore`` (``storage/external/calendar.parquet``); if that
    is absent too, neutral sentinels are returned.

    Feature contract
    ----------------
    macro_mins_to_high   : minutes to the NEXT scheduled high-impact event (capped at a
                           day). Causal — the schedule is known in advance.
    macro_mins_since_high: minutes since the LAST high-impact event (capped).
    macro_in_window      : 1 if within +/- ``window_min`` of a high-impact event, else 0.
    Hypothesis: gold reacts violently around high-impact macro releases (CPI/NFP/FOMC);
    proximity to such windows conditions whether a technical setup is tradeable.
    """
    n = len(bars)
    # normalize to ns so the searchsorted against event times can't mismatch resolution
    # (deep-history bars are ms; the ingested calendar is ns/us).
    t = pd.to_datetime(bars["time_utc"], utc=True).to_numpy().astype("datetime64[ns]")

    if events is None:
        events = ExternalStore().read(store_name)
    if events is None or events.empty or "time_utc" not in events.columns:
        return pd.DataFrame({"macro_mins_to_high": np.full(n, _CAP),
                             "macro_mins_since_high": np.full(n, _CAP),
                             "macro_in_window": np.zeros(n)}, index=bars.index)

    ev = events.copy()
    if "impact" in ev.columns:
        ev = ev[ev["impact"].astype(str).str.lower() == "high"]
    et = np.sort(pd.to_datetime(ev["time_utc"], utc=True).to_numpy().astype("datetime64[ns]"))
    if len(et) == 0:
        return pd.DataFrame({"macro_mins_to_high": np.full(n, _CAP),
                             "macro_mins_since_high": np.full(n, _CAP),
                             "macro_in_window": np.zeros(n)}, index=bars.index)

    # vectorized as-of: next event >= t, previous event <= t
    nxt = np.searchsorted(et, t, side="left")
    prv = nxt - 1
    mins_to = np.full(n, _CAP)
    mins_since = np.full(n, _CAP)
    has_next = nxt < len(et)
    mins_to[has_next] = (et[nxt[has_next]] - t[has_next]) / np.timedelta64(1, "m")
    has_prev = prv >= 0
    mins_since[has_prev] = (t[has_prev] - et[prv[has_prev]]) / np.timedelta64(1, "m")
    mins_to = np.clip(mins_to, 0.0, _CAP)
    mins_since = np.clip(mins_since, 0.0, _CAP)
    in_window = ((mins_to <= window_min) | (mins_since <= window_min)).astype(float)
    return pd.DataFrame({"macro_mins_to_high": mins_to, "macro_mins_since_high": mins_since,
                         "macro_in_window": in_window}, index=bars.index)
