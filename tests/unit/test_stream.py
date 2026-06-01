"""LiveStreamer reconnect + resync behavior (no MT5 required — bridge is faked).

Verifies the contract the user relies on: if the MT5 terminal is down it keeps
retrying, and on (re)connect it backfills and pushes a full ``reset`` snapshot so
the chart fills any gap that opened during downtime.
"""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pandas as pd

from backend.api.stream import LiveStreamer


class _FakeStore:
    def __init__(self) -> None:
        self.merged = 0

    def merge(self, *_a, **_k) -> None:
        self.merged += 1


class _FakeSignal:
    def model_dump(self) -> dict:
        return {"direction": "NO_TRADE", "no_repaint_hash": "x" * 32}


class _FakeService:
    def __init__(self) -> None:
        self.cfg = SimpleNamespace(
            time=SimpleNamespace(policy="tz", server_tz="Etc/GMT-3", server_utc_offset_hours=3),
            validation=SimpleNamespace(max_gap_multiple=1.5, drop_duplicates=True),
        )
        self.spec = SimpleNamespace(name="XAUUSD.s", discovery_patterns=["XAU*"])
        self.store = _FakeStore()

    def latest_signal(self, _tf, refresh=False):  # noqa: ARG002
        return _FakeSignal()

    def candles(self, _tf, limit=500, before=None):  # noqa: ARG002
        return [{"time": 1, "open": 1.0, "high": 1.0, "low": 1.0, "close": 1.0}]


def _fake_clean(_tf, _count) -> pd.DataFrame:
    idx = pd.date_range("2024-01-01", periods=3, freq="h", tz="UTC")
    return pd.DataFrame(
        {"time_utc": idx, "open": 1.0, "high": 1.0, "low": 1.0, "close": 1.0}
    )


async def _drive_reconnect():
    svc = _FakeService()
    streamer = LiveStreamer(svc, interval=0.01)

    # Connect fails the first time (terminal down), succeeds afterwards.
    calls = {"n": 0}

    def fake_connect():
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("terminal down")
        streamer._bridge = object()
        streamer._resolved = "XAUUSD.s"
        streamer._offset = 3

    streamer._connect = fake_connect
    streamer._fetch_clean = _fake_clean

    q = streamer.hub.subscribe("1h")
    await streamer.start()
    try:
        for _ in range(100):  # let it fail once, back off, reconnect, poll
            if streamer.available and not q.empty():
                break
            await asyncio.sleep(0.02)
    finally:
        await streamer.stop()

    msgs = []
    while not q.empty():
        msgs.append(q.get_nowait())
    return calls["n"], streamer.available, msgs


def test_reconnects_after_failure_and_resyncs():
    n_connects, available, msgs = asyncio.run(_drive_reconnect())

    assert n_connects >= 2, "should retry connect after the first failure"
    assert available is True

    # The first candle broadcast after (re)connect must be a full reset snapshot.
    candle_msgs = [m for m in msgs if m["type"] == "candles"]
    assert candle_msgs, "expected a candle broadcast after reconnect"
    assert candle_msgs[0].get("reset") is True
    assert any(m["type"] == "signal" for m in msgs)
