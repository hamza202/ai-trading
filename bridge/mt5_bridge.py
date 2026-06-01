"""Read-only MetaTrader 5 data bridge.

This module pulls OHLCV history and symbol metadata ONLY. It deliberately does
not import or call any order/position/trade function of the MetaTrader5 API,
even though the connected account may permit trading. A unit test greps this
file to enforce that (see tests/unit/test_bridge_readonly.py).

MetaTrader5 is imported lazily so the rest of the backend imports cleanly on
non-Windows machines (and CI) where the package/terminal is absent.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from types import TracebackType

import pandas as pd

from backend.utils.logging import get_logger

log = get_logger("bridge")

# Timeframe label -> MetaTrader5 constant name (resolved lazily).
_TF_CONST_NAME = {
    "1m": "TIMEFRAME_M1",
    "5m": "TIMEFRAME_M5",
    "15m": "TIMEFRAME_M15",
    "30m": "TIMEFRAME_M30",
    "1h": "TIMEFRAME_H1",
    "4h": "TIMEFRAME_H4",
    "1d": "TIMEFRAME_D1",
}

# Raw MT5 rate columns -> our raw column names (still SERVER time at this stage).
_RAW_RENAME = {
    "time": "time",  # server epoch -> handled below
    "open": "open",
    "high": "high",
    "low": "low",
    "close": "close",
    "tick_volume": "tick_volume",
    "spread": "spread_points",
    "real_volume": "real_volume",
}


class BridgeError(RuntimeError):
    pass


@dataclass
class TerminalStatus:
    connected: bool
    company: str
    server: str
    currency: str
    n_symbols: int


class Mt5Bridge:
    """Context-managed, read-only access to a running MT5 terminal."""

    def __init__(self) -> None:
        self._mt5 = None  # lazy

    # -- lifecycle ----------------------------------------------------------- #
    def _ensure_pkg(self):
        if self._mt5 is None:
            try:
                import MetaTrader5 as mt5  # noqa: N813
            except Exception as exc:  # pragma: no cover - platform dependent
                raise BridgeError(f"MetaTrader5 package not importable: {exc}") from exc
            self._mt5 = mt5
        return self._mt5

    def connect(self) -> TerminalStatus:
        mt5 = self._ensure_pkg()
        if not mt5.initialize():
            raise BridgeError(f"mt5.initialize failed: {mt5.last_error()}")
        ti = mt5.terminal_info()
        ai = mt5.account_info()
        syms = mt5.symbols_get()
        status = TerminalStatus(
            connected=bool(getattr(ti, "connected", False)),
            company=getattr(ti, "company", ""),
            server=getattr(ai, "server", "") if ai else "",
            currency=getattr(ai, "currency", "") if ai else "",
            n_symbols=len(syms) if syms else 0,
        )
        if not status.connected:
            raise BridgeError("MT5 terminal is not connected to a server")
        log.info("connected: %s | server=%s | symbols=%d", status.company, status.server, status.n_symbols)
        return status

    def shutdown(self) -> None:
        if self._mt5 is not None:
            self._mt5.shutdown()

    def __enter__(self) -> Mt5Bridge:
        self.connect()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.shutdown()

    # -- symbol resolution --------------------------------------------------- #
    def resolve_symbol(self, name: str | None, patterns: list[str] | None = None) -> str:
        """Return a tradable symbol name, auto-discovering by pattern if needed."""
        mt5 = self._ensure_pkg()
        if name and mt5.symbol_info(name) is not None:
            mt5.symbol_select(name, True)
            return name
        # auto-discovery fallback
        all_syms = [s.name for s in (mt5.symbols_get() or [])]
        for pat in patterns or []:
            regex = "^" + pat.replace("*", ".*") + "$"
            import re

            for s in all_syms:
                if re.match(regex, s, flags=re.IGNORECASE):
                    log.warning("symbol %r not found; auto-discovered %r via %r", name, s, pat)
                    mt5.symbol_select(s, True)
                    return s
        raise BridgeError(f"could not resolve symbol {name!r} (patterns={patterns})")

    # -- time -------------------------------------------------------------- #
    def server_offset_hours(self, symbol: str) -> int:
        """Detect current server->UTC offset (whole hours) from the latest tick."""
        mt5 = self._ensure_pkg()
        tick = mt5.symbol_info_tick(symbol)
        if tick is None:
            raise BridgeError(f"no tick for {symbol}: {mt5.last_error()}")
        server_wall = datetime.utcfromtimestamp(tick.time)  # server clock as naive dt
        utc_now = datetime.utcnow()
        return int(round((server_wall - utc_now).total_seconds() / 3600.0))

    # -- data --------------------------------------------------------------- #
    def _tf_const(self, timeframe: str):
        mt5 = self._ensure_pkg()
        try:
            return getattr(mt5, _TF_CONST_NAME[timeframe])
        except KeyError as exc:
            raise BridgeError(f"unsupported timeframe {timeframe!r}") from exc

    def fetch_recent(self, symbol: str, timeframe: str, count: int) -> pd.DataFrame:
        """Fetch the most recent ``count`` bars as a raw (SERVER-time) DataFrame."""
        mt5 = self._ensure_pkg()
        rates = mt5.copy_rates_from_pos(symbol, self._tf_const(timeframe), 0, count)
        if rates is None or len(rates) == 0:
            raise BridgeError(f"no rates for {symbol}:{timeframe}: {mt5.last_error()}")
        return self._to_raw_frame(rates)

    def fetch_from(
        self, symbol: str, timeframe: str, start: datetime, count: int
    ) -> pd.DataFrame:
        """Fetch ``count`` bars starting at server datetime ``start``."""
        mt5 = self._ensure_pkg()
        rates = mt5.copy_rates_from(symbol, self._tf_const(timeframe), start, count)
        if rates is None or len(rates) == 0:
            raise BridgeError(f"no rates for {symbol}:{timeframe} from {start}: {mt5.last_error()}")
        return self._to_raw_frame(rates)

    def fetch_range(self, symbol: str, timeframe: str, start: datetime, end: datetime) -> pd.DataFrame:
        """Fetch all bars in the server-time window [start, end] as a raw frame.

        Uses ``copy_rates_range`` (no count cap, unlike ``copy_rates_from_pos``), so this
        is the way to pull deep history. Returns an EMPTY frame (not an error) when the
        broker has no data in the window — callers paginate backward until that happens.
        """
        mt5 = self._ensure_pkg()
        rates = mt5.copy_rates_range(symbol, self._tf_const(timeframe), start, end)
        if rates is None or len(rates) == 0:
            return pd.DataFrame()
        return self._to_raw_frame(rates)

    @staticmethod
    def _to_raw_frame(rates) -> pd.DataFrame:
        df = pd.DataFrame(rates)
        # server epoch seconds -> naive datetime representing the SERVER wall clock
        df["time"] = pd.to_datetime(df["time"], unit="s")
        keep = [c for c in _RAW_RENAME if c in df.columns]
        df = df[keep].rename(columns=_RAW_RENAME)
        if "real_volume" not in df.columns:
            df["real_volume"] = 0
        return df
