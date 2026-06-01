"""Reproducible Parquet storage for canonical bars, per (symbol, timeframe).

Layout: ``<root>/<symbol_sanitized>/<timeframe>.parquet``. Writes are validated
against the canonical schema. ``merge`` is idempotent: re-pulling overlapping
history never produces duplicates.
"""

from __future__ import annotations

import contextlib
import os
import re
import threading
import time
from pathlib import Path

import pandas as pd

from .schema import validate_schema
from .validator import clean_frame


def _sanitize(symbol: str) -> str:
    return re.sub(r"[^A-Za-z0-9_]+", "_", symbol)


def _as_utc(ts: pd.Timestamp | str) -> pd.Timestamp:
    """Coerce a string/naive/tz-aware timestamp to a UTC tz-aware Timestamp."""
    t = pd.Timestamp(ts)
    return t.tz_localize("UTC") if t.tzinfo is None else t.tz_convert("UTC")


class ParquetStore:
    def __init__(self, root: str | Path = "storage"):
        self.root = Path(root)
        # Serialize reads and writes on this instance. The live streamer (worker
        # thread) and the API request threads share one ParquetStore, so without
        # this a read can hold the file open exactly when a write tries to
        # os.replace it — which fails with PermissionError on Windows.
        self._lock = threading.RLock()

    def path(self, symbol: str, timeframe: str) -> Path:
        return self.root / _sanitize(symbol) / f"{timeframe}.parquet"

    def exists(self, symbol: str, timeframe: str) -> bool:
        return self.path(symbol, timeframe).exists()

    def write(self, symbol: str, timeframe: str, df: pd.DataFrame) -> Path:
        """Validate and overwrite the stored bars for (symbol, timeframe).

        Writes to a temp file then atomically replaces, so a concurrent reader
        never sees a half-written Parquet file."""
        valid = validate_schema(df, name=f"{symbol}:{timeframe}")
        p = self.path(symbol, timeframe)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_name(f"{p.name}.{os.getpid()}.tmp")
        with self._lock:
            valid.to_parquet(tmp, engine="pyarrow", index=False)
            self._replace_with_retry(tmp, p)
        return p

    @staticmethod
    def _replace_with_retry(tmp: Path, dst: Path, *, attempts: int = 10) -> None:
        """``os.replace`` is atomic but can transiently fail on Windows if another
        handle (a reader, or antivirus) holds the destination — retry briefly."""
        for i in range(attempts):
            try:
                os.replace(tmp, dst)
                return
            except PermissionError:
                if i == attempts - 1:
                    with contextlib.suppress(OSError):
                        tmp.unlink()
                    raise
                time.sleep(0.05)

    def read(
        self,
        symbol: str,
        timeframe: str,
        *,
        start: pd.Timestamp | str | None = None,
        end: pd.Timestamp | str | None = None,
    ) -> pd.DataFrame:
        p = self.path(symbol, timeframe)
        if not p.exists():
            raise FileNotFoundError(f"no stored bars for {symbol}:{timeframe} at {p}")
        with self._lock:
            df = pd.read_parquet(p, engine="pyarrow")
        df = validate_schema(df, name=f"{symbol}:{timeframe}")
        if start is not None:
            df = df[df["time_utc"] >= _as_utc(start)]
        if end is not None:
            df = df[df["time_utc"] <= _as_utc(end)]
        return df.reset_index(drop=True)

    def merge(self, symbol: str, timeframe: str, df: pd.DataFrame) -> Path:
        """Merge new bars into existing storage idempotently (dedupe on time_utc)."""
        new = validate_schema(df, name=f"{symbol}:{timeframe}")
        with self._lock:
            if self.exists(symbol, timeframe):
                existing = pd.read_parquet(self.path(symbol, timeframe), engine="pyarrow")
                combined = pd.concat([existing, new], ignore_index=True)
            else:
                combined = new
            combined, _, _ = clean_frame(combined, drop_duplicates=True)
            return self.write(symbol, timeframe, combined)
