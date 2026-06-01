"""FastAPI app: REST + WebSocket. Serves candles, the latest causal signal, signal
history, and the calibration/performance payload. Enum/reason values are stable
machine keys — the frontend localizes them (ar/en).

A read-only LiveStreamer (MT5 -> WebSocket) runs for the app's lifetime, pushing
live candle + signal updates. If MT5 is unavailable it degrades to static history."""

from __future__ import annotations

import contextlib
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware

from backend.utils.settings import get_settings

from .service import AnalysisService
from .stream import LiveStreamer

settings = get_settings()

_service: AnalysisService | None = None
_streamer: LiveStreamer | None = None


def service() -> AnalysisService:
    global _service
    if _service is None:
        _service = AnalysisService()
    return _service


def streamer() -> LiveStreamer:
    global _streamer
    if _streamer is None:
        _streamer = LiveStreamer(service())
    return _streamer


@asynccontextmanager
async def lifespan(app: FastAPI):
    await streamer().start()  # connects MT5 if available; otherwise a no-op
    try:
        yield
    finally:
        await streamer().stop()


app = FastAPI(title="XAU Trade-Intelligence API", version="0.1.0", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=list(settings.cors_origins),
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/api/health")
def health() -> dict:
    svc = service()
    return {
        "status": "ok",
        "symbol": svc.spec.name,
        "model_loaded": svc.bundle is not None,
        "live": streamer().available,
    }


_TIMEFRAMES = {"1m", "5m", "15m", "30m", "1h", "4h", "1d"}


def _check_tf(timeframe: str) -> None:
    if timeframe not in _TIMEFRAMES:
        raise HTTPException(status_code=400, detail=f"unsupported timeframe {timeframe!r}")


@app.get("/api/candles")
def candles(timeframe: str = "1h", limit: int = 500, before: int | None = None) -> dict:
    """Candles for the chart. ``before`` (epoch seconds) lazy-loads older history."""
    _check_tf(timeframe)
    limit = max(1, min(limit, 5000))
    try:
        return {"timeframe": timeframe, "candles": service().candles(timeframe, limit, before)}
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e)) from e


@app.get("/api/signal")
def signal(timeframe: str = "1h", refresh: bool = False) -> dict:
    _check_tf(timeframe)
    try:
        return service().latest_signal(timeframe, refresh=refresh).model_dump()
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e)) from e


@app.get("/api/signals/history")
def signals_history(limit: int = 100) -> dict:
    return {"signals": service().sig_store.read_signals(limit)}


@app.get("/api/performance")
def performance() -> dict:
    return service().performance()


_VARIANTS = {"baseline", "llm_filtered"}


@app.get("/api/trades")
def trades(timeframe: str = "1h", limit: int = 10, mode: str = "all",
           variant: str = "baseline") -> dict:
    """Last ``limit`` strategy trades for the chart overlay. ``mode``: all | taken.
    ``variant``: baseline | llm_filtered (round-19 LLM modifications — a comparison view,
    NOT a proven edge; see /api/performance for the cost-aware verdict)."""
    _check_tf(timeframe)
    limit = max(1, min(limit, 5000))  # allow the chart to request ALL trades
    mode = mode if mode in {"all", "taken"} else "all"
    variant = variant if variant in _VARIANTS else "baseline"
    try:
        return {"timeframe": timeframe, "mode": mode, "variant": variant,
                "trades": service().trades(timeframe, limit, mode, variant)}
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e)) from e


@app.get("/api/backtest/summary")
def backtest_summary(timeframe: str = "1h", mode: str = "taken", variant: str = "baseline") -> dict:
    """Aggregate historical strategy outcomes (win rate, R:R, equity in R) for the
    Replay page. GROSS of costs — the cost-aware OOS verdict is on /api/performance.
    ``variant``: baseline | llm_filtered."""
    _check_tf(timeframe)
    mode = mode if mode in {"all", "taken"} else "taken"
    variant = variant if variant in _VARIANTS else "baseline"
    try:
        return service().backtest_summary(timeframe, mode, variant=variant)
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e)) from e


@app.websocket("/ws/stream")
async def ws_stream(ws: WebSocket, timeframe: str = "1h") -> None:
    """Live candle + signal stream.

    On connect: ensure storage is current (poll once, no-op if MT5 is down), send a
    full snapshot (``reset``), then forward incremental updates. Candle messages with
    ``reset`` replace the series; without it the chart applies ``series.update``."""
    if timeframe not in _TIMEFRAMES:
        await ws.close(code=1008)
        return
    await ws.accept()
    st = streamer()
    with contextlib.suppress(Exception):
        await st.poll(timeframe)  # refresh storage to "now" before the snapshot

    # Initial snapshot from storage (closed bars only) + latest signal.
    try:
        window = service().candles(timeframe, 500)
        sig = service().latest_signal(timeframe)
    except Exception:
        window, sig = [], None
    with contextlib.suppress(Exception):
        await ws.send_json({"type": "candles", "timeframe": timeframe, "reset": True, "bars": window})
        if sig is not None:
            await ws.send_json({"type": "signal", **sig.model_dump()})

    q = st.hub.subscribe(timeframe)
    try:
        while True:
            await ws.send_json(await q.get())
    except WebSocketDisconnect:
        return
    except Exception:
        with contextlib.suppress(Exception):
            await ws.close()
    finally:
        st.hub.unsubscribe(timeframe, q)
