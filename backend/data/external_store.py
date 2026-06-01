"""Generic store for EXTERNAL time-series data (economic calendar, COT, options-IV …).

This is the on-ramp for data that carries signal the OHLCV bars cannot — the only
lever the research found that could move discrimination above the ~0.50 ceiling. Each
dataset is a UTC-time-indexed parquet table under ``storage/external/<name>.parquet``
with at least a ``time_utc`` column; the rest are dataset-specific columns.

Causality is the caller's responsibility (see ``backend/features/macro.py``): SCHEDULED
fields (an event's announced time) are known in advance and may be used as-of; OUTCOME
fields (the released value) are only known at/after their timestamp and must be lagged.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd


class ExternalStore:
    def __init__(self, root: str | Path = "storage/external") -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def path(self, name: str) -> Path:
        return self.root / f"{name}.parquet"

    def exists(self, name: str) -> bool:
        return self.path(name).exists()

    def write(self, name: str, df: pd.DataFrame) -> Path:
        if "time_utc" not in df.columns:
            raise ValueError(f"external dataset {name!r} needs a 'time_utc' column")
        out = df.copy()
        out["time_utc"] = pd.to_datetime(out["time_utc"], utc=True)
        out = out.sort_values("time_utc").drop_duplicates("time_utc").reset_index(drop=True)
        p = self.path(name)
        out.to_parquet(p, engine="pyarrow", index=False)
        return p

    def merge(self, name: str, df: pd.DataFrame) -> Path:
        if self.exists(name):
            existing = pd.read_parquet(self.path(name), engine="pyarrow")
            df = pd.concat([existing, df], ignore_index=True)
        return self.write(name, df)

    def read(self, name: str) -> pd.DataFrame | None:
        if not self.exists(name):
            return None
        df = pd.read_parquet(self.path(name), engine="pyarrow")
        df["time_utc"] = pd.to_datetime(df["time_utc"], utc=True)
        return df.sort_values("time_utc").reset_index(drop=True)
