"""Causal fundamental gold-driver features from FRED macro series (the new-signal lever).

Gold is driven far more by REAL YIELDS and the US DOLLAR than by its own candles. These
daily series (10Y TIPS real yield = DFII10, broad dollar index = DTWEXBGS) are ingested
into the external store by ``scripts/fetch_fundamentals.py`` and merged here.

CAUSALITY (leakage-audit): each daily value is treated as available only AFTER a release
lag (``release_lag_days``, default 1 business day) — so a bar uses the most recent value
that had already been published by that bar's time (backward as-of merge on an
``available_at`` stamp). Neutral sentinels when no data is ingested. Freeze-tested.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from backend.data.external_store import ExternalStore

_FUND_COLS = ["fund_real_yield", "fund_real_yield_chg5", "fund_dollar_chg5"]


def fundamental_features(
    bars: pd.DataFrame,
    fundamentals: pd.DataFrame | None = None,
    *,
    release_lag_days: int = 1,
    store_name: str = "fundamentals",
) -> pd.DataFrame:
    """Return causal fundamental features aligned 1:1 to ``bars``.

    ``fundamentals`` (optional): DataFrame[time_utc, real_yield, dollar] (daily). Loaded
    from the external store if omitted; neutral sentinels if absent.

    Feature contract
    ----------------
    fund_real_yield      : last published 10Y real yield (%). Gold ~ -real yield.
    fund_real_yield_chg5 : 5-business-day change in the real yield (rising yields pressure gold).
    fund_dollar_chg5     : 5-business-day % change in the broad dollar index (USD up ~ gold down).
    All values lagged by ``release_lag_days`` so only already-published data is used.
    """
    n = len(bars)
    zero = pd.DataFrame({c: np.zeros(n) for c in _FUND_COLS}, index=bars.index)

    if fundamentals is None:
        fundamentals = ExternalStore().read(store_name)
    if fundamentals is None or fundamentals.empty or "real_yield" not in fundamentals.columns:
        return zero

    f = fundamentals.copy()
    f["time_utc"] = pd.to_datetime(f["time_utc"], utc=True)
    f = f.sort_values("time_utc").reset_index(drop=True)
    f["fund_real_yield"] = pd.to_numeric(f["real_yield"], errors="coerce")
    f["fund_real_yield_chg5"] = f["fund_real_yield"].diff(5)
    if "dollar" in f.columns:
        d = pd.to_numeric(f["dollar"], errors="coerce")
        f["fund_dollar_chg5"] = d.pct_change(5) * 100.0
    else:
        f["fund_dollar_chg5"] = 0.0
    # availability stamp: a daily value is usable only after the release lag.
    f["available_at"] = f["time_utc"] + pd.Timedelta(days=release_lag_days)
    f = f.dropna(subset=["fund_real_yield"]).sort_values("available_at")

    left = pd.DataFrame({"time_utc": pd.to_datetime(bars["time_utc"], utc=True)}).sort_values("time_utc")
    # merge_asof requires identical datetime resolution on both keys. Deep-history bars are
    # datetime64[ms] (epoch-ms CSV) while the external series is us/ns — normalize both to ns.
    left["time_utc"] = left["time_utc"].astype("datetime64[ns, UTC]")
    f["available_at"] = f["available_at"].astype("datetime64[ns, UTC]")
    merged = pd.merge_asof(left, f[["available_at", *_FUND_COLS]],
                           left_on="time_utc", right_on="available_at", direction="backward")
    merged = merged.set_index(left.index).reindex(bars.index)
    out = merged[_FUND_COLS].astype(float)
    return out.fillna(0.0)
