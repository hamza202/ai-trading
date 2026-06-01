"""The offline LLM analyst must assemble a correct, cache-friendly, Opus-4.8-safe request
and parse the response — verified WITHOUT network (httpx.post is mocked). It must never put
per-run data in the cached system block, and never send parameters Opus 4.8 rejects."""

from __future__ import annotations

import json

import pytest

from backend.research import llm_analyst


class _FakeResp:
    status_code = 200

    def __init__(self, body):
        self._body = body
        self.text = json.dumps(body)

    def json(self):
        return self._body


def _patch(monkeypatch, capture: dict, *, status=200, body=None):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test-key")

    def fake_post(url, headers=None, json=None, timeout=None):  # noqa: A002
        capture["url"] = url
        capture["headers"] = headers
        capture["body"] = json
        r = _FakeResp(body or {"content": [{"type": "text", "text": "تحليل عربي"}],
                               "usage": {"cache_read_input_tokens": 5}, "model": "claude-opus-4-8"})
        r.status_code = status
        return r

    monkeypatch.setattr(llm_analyst.httpx, "post", fake_post)


def test_request_is_cache_friendly_and_opus48_safe(monkeypatch):
    cap: dict = {}
    _patch(monkeypatch, cap)
    diag = {"n_trades": 100, "win_rate": 0.44, "avg_net": -23.0, "diagnosis": ["COSTS DOMINATE: ..."]}
    out = llm_analyst.analyze(diag, suggestions=[{"failure": "COSTS_DOMINATE"}], label="15m/confluence")

    body = cap["body"]
    # correct endpoint + headers
    assert cap["url"].endswith("/v1/messages")
    assert cap["headers"]["x-api-key"] == "sk-test-key"
    assert cap["headers"]["anthropic-version"] == "2023-06-01"
    # Opus 4.8 safety: no rejected sampling/thinking-budget params
    for forbidden in ("temperature", "top_p", "top_k", "budget_tokens"):
        assert forbidden not in body
    # system is cached; the data is NOT in the system block (cache-friendly + review boundary)
    assert body["system"][0]["cache_control"] == {"type": "ephemeral"}
    assert "n_trades" not in body["system"][0]["text"]
    # per-run data rides in the user turn, after the cache breakpoint
    user_text = body["messages"][0]["content"]
    assert "n_trades" in user_text and "COSTS DOMINATE" in user_text
    # response parsed to text + usage
    assert out["text"] == "تحليل عربي" and out["usage"]["cache_read_input_tokens"] == 5


def test_missing_key_raises(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    # neutralize .env fallback so the test is hermetic
    monkeypatch.setattr(llm_analyst, "_api_key",
                        lambda: (_ for _ in ()).throw(RuntimeError("ANTHROPIC_API_KEY not found")))
    with pytest.raises(RuntimeError, match="ANTHROPIC_API_KEY"):
        llm_analyst.analyze({"n_trades": 1})


def test_api_error_surfaces(monkeypatch):
    cap: dict = {}
    _patch(monkeypatch, cap, status=429, body={"error": "rate limited"})
    with pytest.raises(RuntimeError, match="429"):
        llm_analyst.analyze({"n_trades": 1}, label="x")


def test_user_payload_is_valid_json_block(monkeypatch):
    cap: dict = {}
    _patch(monkeypatch, cap)
    llm_analyst.analyze({"a": 1, "b": float("nan")}, label="t")
    user_text = cap["body"]["messages"][0]["content"]
    block = user_text.split("```json", 1)[1].rsplit("```", 1)[0]
    parsed = json.loads(block)  # must be parseable (default=float handles non-serializables)
    assert parsed["strategy_label"] == "t" and "diagnostics" in parsed
    assert parsed["analysis_focus"] == "5m_quality_over_quantity"
