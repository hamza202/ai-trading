from pathlib import Path

import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

HAS_DATA = (Path("storage") / "XAUUSD_s" / "1h.parquet").exists()
pytestmark = pytest.mark.skipif(not HAS_DATA, reason="requires stored XAUUSD.s data")


@pytest.fixture(scope="module")
def client():
    from backend.api.app import app

    return TestClient(app)


def test_health(client):
    r = client.get("/api/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


def test_candles(client):
    r = client.get("/api/candles", params={"timeframe": "1h", "limit": 50})
    body = r.json()
    assert r.status_code == 200
    assert len(body["candles"]) == 50
    c = body["candles"][0]
    assert {"time", "open", "high", "low", "close"} <= set(c)
    assert c["high"] >= c["low"]


def test_signal_schema(client):
    r = client.get("/api/signal", params={"timeframe": "1h"})
    s = r.json()
    assert r.status_code == 200
    assert s["direction"] in {"LONG", "SHORT", "NO_TRADE"}
    assert 0 <= s["confidence"] <= 100
    assert len(s["no_repaint_hash"]) == 32


def test_performance(client):
    r = client.get("/api/performance")
    assert r.status_code == 200
    body = r.json()
    # Stable machine keys only — no English prose on the wire (frontend localizes).
    assert body["verdict_key"] in {"no_edge", "edge", "inconclusive", "no_model"}
    assert "disclaimer_key" in body


def test_signal_rejects_bad_timeframe(client):
    r = client.get("/api/signal", params={"timeframe": "7y"})
    assert r.status_code == 400
