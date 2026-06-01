"""Live MT5 -> WebSocket streamer (read-only).

Polls the running MT5 terminal for the most recent bars, persists the CLOSED bars
to the Parquet store (idempotent), and broadcasts incremental candle + signal
updates to subscribed WebSocket clients.

No-repaint guarantee: the forming (still-open) bar is broadcast for the chart's
live movement but is NEVER written to storage and NEVER fed to the signal. The
decision engine reads storage, so it only ever sees CLOSED bars and stays causal.

Graceful degradation: if MT5 is unavailable (terminal not running, non-Windows,
package absent), the streamer is a no-op and the API still serves static history.
Read-only by construction — it uses the bridge, which never touches orders.
"""

from __future__ import annotations

import asyncio
import contextlib

import pandas as pd

from backend.data.ingest import raw_to_canonical
from backend.data.validator import validate
from backend.utils.logging import get_logger

log = get_logger("stream")

# First poll of a timeframe backfills enough bars to cover any downtime; later
# polls only need the freshest tail.
_BACKFILL_COUNT = 1000
_INCREMENTAL_COUNT = 5


def to_chart_bars(df: pd.DataFrame) -> list[dict]:
    """Canonical bars -> the chart's {time(epoch s), o,h,l,c} list."""
    epoch = pd.Timestamp("1970-01-01", tz="UTC")
    t = (pd.to_datetime(df["time_utc"], utc=True) - epoch) // pd.Timedelta(seconds=1)
    return [
        {"time": int(ts), "open": float(o), "high": float(h), "low": float(lo), "close": float(c)}
        for ts, o, h, lo, c in zip(
            t, df["open"], df["high"], df["low"], df["close"], strict=True
        )
    ]


class StreamHub:
    """Per-timeframe fan-out of messages to subscriber queues (bounded; drops
    oldest under backpressure so a slow client never blocks the poller)."""

    def __init__(self) -> None:
        self._subs: dict[str, set[asyncio.Queue]] = {}

    def subscribe(self, timeframe: str) -> asyncio.Queue:
        q: asyncio.Queue = asyncio.Queue(maxsize=64)
        self._subs.setdefault(timeframe, set()).add(q)
        return q

    def unsubscribe(self, timeframe: str, q: asyncio.Queue) -> None:
        subs = self._subs.get(timeframe)
        if subs:
            subs.discard(q)
            if not subs:
                self._subs.pop(timeframe, None)

    def active_timeframes(self) -> list[str]:
        return [tf for tf, subs in self._subs.items() if subs]

    def publish(self, timeframe: str, message: dict) -> None:
        for q in list(self._subs.get(timeframe, ())):
            if q.full():
                with contextlib.suppress(asyncio.QueueEmpty):
                    q.get_nowait()  # drop oldest, keep the latest state
            with contextlib.suppress(asyncio.QueueFull):
                q.put_nowait(message)


class LiveStreamer:
    """Owns the MT5 connection and the polling loop. One instance per app."""

    def __init__(self, service, *, interval: float = 2.0) -> None:
        self.service = service
        self.cfg = service.cfg
        self.spec = service.spec
        self.interval = interval
        self.hub = StreamHub()
        self.available = False
        self._bridge = None
        self._resolved: str | None = None
        self._offset: int = 0
        self._task: asyncio.Task | None = None
        self._lock = asyncio.Lock()  # serialize all MT5 + store access
        self._last_closed: dict[str, pd.Timestamp] = {}

    # -- lifecycle ----------------------------------------------------------- #
    async def start(self) -> None:
        # The loop owns (re)connection, so a terminal that is down at startup — or
        # closed and reopened later — is handled identically: keep retrying.
        self._task = asyncio.create_task(self._run())

    def _connect(self) -> None:
        from bridge.mt5_bridge import Mt5Bridge

        self._bridge = Mt5Bridge()
        self._bridge.connect()
        self._resolved = self._bridge.resolve_symbol(self.spec.name, self.spec.discovery_patterns)
        if self.cfg.time.policy == "auto":
            self._offset = self._bridge.server_offset_hours(self._resolved)
        else:
            self._offset = self.cfg.time.server_utc_offset_hours

    def _safe_shutdown(self) -> None:
        if self._bridge is not None:
            with contextlib.suppress(Exception):
                self._bridge.shutdown()
        self._bridge = None

    async def stop(self) -> None:
        if self._task:
            self._task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._task
        await asyncio.to_thread(self._safe_shutdown)

    # -- polling ------------------------------------------------------------- #
    async def _run(self) -> None:
        """Connect, then poll forever. On any failure (terminal closed, dropped
        connection) mark unavailable and reconnect with capped backoff. After a
        successful (re)connect, ``_last_closed`` is cleared so the next poll
        backfills and pushes a full reset snapshot — filling any downtime gap."""
        backoff = 1.0
        while True:
            try:
                if not self.available:
                    await asyncio.to_thread(self._connect)
                    self.available = True
                    self._last_closed.clear()
                    backoff = 1.0
                    log.info("live stream connected: %s (offset=%+d)", self._resolved, self._offset)
                for tf in self.hub.active_timeframes():
                    await self.poll(tf)
                await asyncio.sleep(self.interval)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                was_up = self.available
                self.available = False
                self._last_closed.clear()
                await asyncio.to_thread(self._safe_shutdown)
                delay = min(backoff, 5.0)
                if was_up:
                    log.warning("live stream lost (%s); reconnecting", exc)
                else:
                    log.debug("live stream connect retry in %.0fs (%s)", delay, exc)
                await asyncio.sleep(delay)
                backoff = min(backoff * 2, 5.0)

    async def poll(self, timeframe: str) -> None:
        """Fetch latest bars, persist the closed ones, broadcast candle + signal.

        Safe to call on-demand (e.g. when a client connects) and from the loop;
        the lock serializes them. No-op if MT5 is unavailable."""
        if not self.available:
            return
        async with self._lock:
            is_backfill = timeframe not in self._last_closed
            count = _BACKFILL_COUNT if is_backfill else _INCREMENTAL_COUNT
            clean = await asyncio.to_thread(self._fetch_clean, timeframe, count)
            if clean is None or len(clean) < 2:
                return
            closed = clean.iloc[:-1]  # all but the forming bar
            # Persist only CLOSED bars -> the signal engine never sees the forming bar.
            await asyncio.to_thread(self.service.store.merge, self._resolved, timeframe, closed)
            if is_backfill:
                # First poll (startup or after a reconnect): push a full snapshot so
                # subscribers fill any bars that closed during downtime — no chart gap.
                window = await asyncio.to_thread(self.service.candles, timeframe, 500)
                self.hub.publish(
                    timeframe,
                    {"type": "candles", "timeframe": timeframe, "reset": True, "bars": window},
                )
            else:
                # Broadcast the recently-closed + forming bars; the chart applies
                # series.update (updates the forming bar, finalizes the just-closed one).
                self.hub.publish(
                    timeframe,
                    {"type": "candles", "timeframe": timeframe, "bars": to_chart_bars(clean.tail(2))},
                )
            newest_closed = pd.Timestamp(closed["time_utc"].iloc[-1])
            if self._last_closed.get(timeframe) != newest_closed:
                self._last_closed[timeframe] = newest_closed
                sig = await asyncio.to_thread(self._recompute_signal, timeframe)
                self.hub.publish(timeframe, {"type": "signal", **sig.model_dump()})

    def _recompute_signal(self, timeframe: str):
        return self.service.latest_signal(timeframe, refresh=True)

    def _fetch_clean(self, timeframe: str, count: int):
        raw = self._bridge.fetch_recent(self._resolved, timeframe, count)
        canon = raw_to_canonical(raw, self.cfg, offset_hours=self._offset)
        clean, _ = validate(
            canon,
            timeframe,
            max_gap_multiple=self.cfg.validation.max_gap_multiple,
            drop_duplicates=self.cfg.validation.drop_duplicates,
        )
        return clean.sort_values("time_utc").reset_index(drop=True)
