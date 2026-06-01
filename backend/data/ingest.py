"""Ingestion pipeline: raw server-time bars -> UTC canonical -> validate -> store.

The conversion step is the single place server time becomes UTC, so it is the
single place a timezone bug could enter — and it is unit-tested without MT5.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from backend.utils.config import Config, SymbolsConfig
from backend.utils.logging import get_logger

from .parquet_store import ParquetStore
from .schema import CANONICAL_COLUMNS, validate_schema
from .timeutils import server_to_utc
from .validator import ValidationReport, validate

log = get_logger("ingest")


def raw_to_canonical(raw: pd.DataFrame, cfg: Config, *, offset_hours: int) -> pd.DataFrame:
    """Convert a raw (server-time) bridge frame to the canonical UTC schema."""
    df = raw.copy()
    df["time_utc"] = server_to_utc(
        df["time"],
        policy=cfg.time.policy,
        server_tz=cfg.time.server_tz,
        offset_hours=offset_hours,
    )
    for col in ("tick_volume", "spread_points", "real_volume"):
        if col not in df.columns:
            df[col] = 0
    df = df[CANONICAL_COLUMNS]
    return validate_schema(df, name="ingest")


@dataclass
class IngestResult:
    symbol: str
    timeframe: str
    n_bars: int
    path: str
    report: ValidationReport


def ingest_symbol(
    bridge,
    store: ParquetStore,
    cfg: Config,
    syms: SymbolsConfig,
    *,
    symbol_key: str | None = None,
    count: int = 50_000,
    timeframes: list[str] | None = None,
) -> list[IngestResult]:
    """Pull, convert, validate, and store all configured timeframes for a symbol."""
    spec = syms.get(symbol_key)
    resolved = bridge.resolve_symbol(spec.name, spec.discovery_patterns)

    if cfg.time.policy == "auto":
        offset = bridge.server_offset_hours(resolved)
        log.info("auto-detected server offset: UTC+%d", offset)
    else:
        offset = cfg.time.server_utc_offset_hours

    results: list[IngestResult] = []
    for tf in (timeframes or cfg.timeframes):
        raw = bridge.fetch_recent(resolved, tf, count)
        canon = raw_to_canonical(raw, cfg, offset_hours=offset)
        clean, report = validate(
            canon, tf, max_gap_multiple=cfg.validation.max_gap_multiple,
            drop_duplicates=cfg.validation.drop_duplicates,
        )
        path = store.merge(resolved, tf, clean)
        log.info("%s:%s -> %s | %s", resolved, tf, path, report.summary())
        results.append(
            IngestResult(symbol=resolved, timeframe=tf, n_bars=len(clean), path=str(path), report=report)
        )
    return results
