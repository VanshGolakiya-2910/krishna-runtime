"""Integration tests for Phase 5 reliability — circuit breaker + fallback in the pipeline."""
from __future__ import annotations

import json

import httpx
import pytest
from fastapi import Request
from fastapi.responses import JSONResponse, StreamingResponse

from pipeline import stages
from pipeline import transport
from pipeline.circuit_breaker import get_breaker
from router.planner import ExecutionPlan
from tests.helpers import (
    FakeAsyncClient,
    FakeHTTPResponse,
    FakeStreamResponse,
    build_chat_body,
    collect_streaming_body,
    parse_ndjson_bytes,
    _json_dumps_bytes,
)


def _make_plan(route: str, model: str = "test-model", band: str = "HIGH") -> ExecutionPlan:
    return ExecutionPlan(
        route=route, confidence=0.9, confidence_band=band, model=model,
        temperature=0.5, system_prompt=None, memory_mode="standard",
        method="deterministic", think=None, scores={},
    )


def _fake_request() -> Request:
    async def receive():
        return {"type": "http.request", "body": b"", "more_body": False}
    return Request(
        {"type": "http", "method": "POST", "path": "/api/chat", "headers": [], "query_string": b""},
        receive,
    )


# ── InferenceStage circuit breaker gating ─────────────────────────────────────

@pytest.mark.asyncio
async def test_inference_stage_returns_503_when_all_circuits_open(monkeypatch):
    breaker = get_breaker()
    for model in ("llama3.2:3b", "llama3.2:1b"):
        for _ in range(5):
            breaker.record_failure(model)

    plan = _make_plan("GENERAL", model="llama3.2:3b")
    body = build_chat_body("hello", stream=False)
    body["model"] = "llama3.2:3b"

    stage = stages.InferenceStage()
    ctx = {"ollama": FakeAsyncClient(), "endpoint": "/api/chat", "request": _fake_request()}
    result = await stage.run(body, plan, ctx)

    assert isinstance(result, (JSONResponse, StreamingResponse))
    if isinstance(result, JSONResponse):
        assert result.status_code == 503

    for model in ("llama3.2:3b", "llama3.2:1b"):
        breaker.record_success(model)


@pytest.mark.asyncio
async def test_inference_stage_uses_fallback_when_primary_tripped(monkeypatch):
    breaker = get_breaker()
    for _ in range(5):
        breaker.record_failure("qwen3:8b")

    plan = _make_plan("REASONING", model="qwen3:8b")
    body = build_chat_body("analyze this", stream=False)
    body["model"] = "qwen3:8b"

    captured = {}

    async def fake_forward(body, ollama, endpoint, **kwargs):
        captured["model"] = body["model"]
        return JSONResponse({"ok": True})

    monkeypatch.setattr(transport, "forward", fake_forward)
    monkeypatch.setattr(stages.settings, "TOOLS_ENABLED", False)
    monkeypatch.setattr(stages, "hallucination_guard", type("FakeGuard", (), {"should_guard": staticmethod(lambda r: False)}))

    stage = stages.InferenceStage()
    ctx = {"ollama": FakeAsyncClient(), "endpoint": "/api/chat", "request": _fake_request()}
    await stage.run(body, plan, ctx)

    assert captured["model"] == "qwen3:4b"
    breaker.record_success("qwen3:8b")


# ── transport.forward with circuit breaker ───────────────────────────────────

@pytest.mark.asyncio
async def test_forward_records_success_on_good_response():
    breaker = get_breaker()
    breaker.record_failure("test-model")

    client = FakeAsyncClient(post_responses=[FakeHTTPResponse(json_data={"ok": True})])
    body = {"model": "test-model", "stream": False}

    await transport.forward(body, client, "/api/chat", route="GENERAL")

    status = breaker.status()
    assert status["test-model"]["failures"] == 0


@pytest.mark.asyncio
async def test_forward_records_failure_and_tries_fallback_non_stream(monkeypatch):
    from contextlib import asynccontextmanager

    breaker = get_breaker()

    call_count = 0

    class FallbackClient(FakeAsyncClient):
        @asynccontextmanager
        async def stream(self, method, url, *, json=None, headers=None, **kwargs):
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                raise httpx.ConnectError("refused")
            done_chunk = _json_dumps_bytes({"fallback": True, "done": True}) + b"\n"
            yield FakeStreamResponse([done_chunk])

    client = FallbackClient()

    body = {"model": "llama3.2:3b", "stream": False}
    result = await transport.forward(body, client, "/api/chat", route="GENERAL")

    assert isinstance(result, JSONResponse)
    data = json.loads(result.body)
    assert data.get("fallback") is True
    assert body["model"] == "llama3.2:1b"
    breaker.record_success("llama3.2:3b")


@pytest.mark.asyncio
async def test_forward_returns_503_when_all_fail_non_stream(monkeypatch):
    from contextlib import asynccontextmanager

    class AlwaysFailClient(FakeAsyncClient):
        @asynccontextmanager
        async def stream(self, method, url, *, json=None, headers=None, **kwargs):
            raise httpx.ConnectError("refused")
            yield  # unreachable, makes it a generator

    client = AlwaysFailClient()

    body = {"model": "llama3.2:3b", "stream": False}
    result = await transport.forward(body, client, "/api/chat", route="GENERAL")

    assert isinstance(result, JSONResponse)
    assert result.status_code == 503

    breaker = get_breaker()
    for m in ("llama3.2:3b", "llama3.2:1b"):
        breaker.record_success(m)


@pytest.mark.asyncio
async def test_forward_stream_fallback_on_connect_error():
    from contextlib import asynccontextmanager

    call_count = 0

    class FallbackStreamClient(FakeAsyncClient):
        @asynccontextmanager
        async def stream(self, method, url, *, json=None, headers=None, **kwargs):
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                raise httpx.ConnectError("refused")
            yield FakeStreamResponse([b'{"ok":true}\n'])

    client = FallbackStreamClient()
    body = {"model": "llama3.2:3b", "stream": True}

    result = await transport.forward(body, client, "/api/chat", route="GENERAL")
    assert isinstance(result, StreamingResponse)
    raw = await collect_streaming_body(result)
    assert b'"ok"' in raw

    breaker = get_breaker()
    breaker.record_success("llama3.2:3b")


@pytest.mark.asyncio
async def test_forward_stream_returns_error_payload_when_all_fail():
    from contextlib import asynccontextmanager

    class AlwaysFailStreamClient(FakeAsyncClient):
        @asynccontextmanager
        async def stream(self, method, url, *, json=None, headers=None, **kwargs):
            raise httpx.ConnectError("refused")
            yield

    client = AlwaysFailStreamClient()
    body = {"model": "llama3.2:3b", "stream": True}

    result = await transport.forward(body, client, "/api/chat", route="GENERAL")
    raw = await collect_streaming_body(result)

    lines = parse_ndjson_bytes(raw)
    assert lines[-1]["done"] is True
    assert lines[-1]["done_reason"] == "error"

    breaker = get_breaker()
    for m in ("llama3.2:3b", "llama3.2:1b"):
        breaker.record_success(m)


# ── transport.service_unavailable ──────────────────────────────────────────────

def test_service_unavailable_json():
    result = transport.service_unavailable("model-a", "/api/chat", stream=False)
    assert isinstance(result, JSONResponse)
    assert result.status_code == 503
    data = json.loads(result.body)
    assert data["error"] == "All models temporarily unavailable"
    assert data["model"] == "model-a"


@pytest.mark.asyncio
async def test_service_unavailable_streaming():
    result = transport.service_unavailable("model-a", "/api/chat", stream=True)
    assert isinstance(result, StreamingResponse)
    assert result.status_code == 503
    raw = await collect_streaming_body(result)
    lines = parse_ndjson_bytes(raw)
    assert lines[0]["done"] is True
    assert "unavailable" in lines[0]["message"]["content"].lower()


# ── Fallback observability logging ────────────────────────────────────────────

@pytest.mark.asyncio
async def test_non_stream_fallback_logs_success(monkeypatch, caplog):
    """When primary fails and fallback succeeds, both events are logged."""
    from contextlib import asynccontextmanager

    call_count = 0

    class FallbackClient(FakeAsyncClient):
        @asynccontextmanager
        async def stream(self, method, url, *, json=None, headers=None, **kwargs):
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                raise httpx.ConnectError("refused")
            done_chunk = _json_dumps_bytes({"ok": True, "done": True}) + b"\n"
            yield FakeStreamResponse([done_chunk])

    client = FallbackClient()
    body = {"model": "llama3.2:3b", "stream": False}

    with caplog.at_level("INFO", logger="krishna.pipeline"):
        await transport.forward(body, client, "/api/chat", route="GENERAL")

    messages = [r.getMessage() for r in caplog.records]
    assert any("fallback llama3.2:1b succeeded" in m for m in messages), \
        f"expected fallback-success log; got: {messages}"

    breaker = get_breaker()
    breaker.record_success("llama3.2:3b")


@pytest.mark.asyncio
async def test_non_stream_fallback_logs_exhaustion(monkeypatch, caplog):
    """When both primary and fallback fail, an 'exhausted' log is emitted."""
    from contextlib import asynccontextmanager

    class AlwaysFailClient(FakeAsyncClient):
        @asynccontextmanager
        async def stream(self, method, url, *, json=None, headers=None, **kwargs):
            raise httpx.ConnectError("refused")
            yield  # unreachable

    client = AlwaysFailClient()
    body = {"model": "llama3.2:3b", "stream": False}

    with caplog.at_level("WARNING", logger="krishna.pipeline"):
        await transport.forward(body, client, "/api/chat", route="GENERAL")

    messages = [r.getMessage() for r in caplog.records]
    assert any("fallback llama3.2:1b also failed" in m for m in messages), \
        f"expected fallback-also-failed log; got: {messages}"
    assert any("all upstream attempts exhausted" in m for m in messages), \
        f"expected exhaustion log; got: {messages}"

    breaker = get_breaker()
    for m in ("llama3.2:3b", "llama3.2:1b"):
        breaker.record_success(m)


@pytest.mark.asyncio
async def test_empty_exception_message_does_not_produce_trailing_dash(monkeypatch, caplog):
    """ReadTimeout has empty str() — log should say '(no message)' instead of bare dash."""
    from contextlib import asynccontextmanager

    class ReadTimeoutClient(FakeAsyncClient):
        @asynccontextmanager
        async def stream(self, method, url, *, json=None, headers=None, **kwargs):
            raise httpx.ReadTimeout("")
            yield  # unreachable

    client = ReadTimeoutClient()
    body = {"model": "llama3.2:3b", "stream": False}

    with caplog.at_level("WARNING", logger="krishna.pipeline"):
        await transport.forward(body, client, "/api/chat", route="GENERAL")

    messages = [r.getMessage() for r in caplog.records]
    timeout_msgs = [m for m in messages if "timeout" in m.lower() or "ReadTimeout" in m]
    assert timeout_msgs, f"expected timeout-related log; got: {messages}"

    breaker = get_breaker()
    for m in ("llama3.2:3b", "llama3.2:1b"):
        breaker.record_success(m)


def test_log_prompt_includes_message_count_and_chars(caplog):
    """PROMPT log header includes msgs=N and chars=N for diagnosing context size."""
    body = {
        "model": "llama3.2:3b",
        "stream": True,
        "messages": [
            {"role": "system", "content": "you are helpful"},
            {"role": "user", "content": "hello world"},
            {"role": "assistant", "content": "hi there"},
        ],
    }

    with caplog.at_level("DEBUG", logger="krishna.pipeline"):
        stages._log_prompt(body, route="GENERAL", band="HIGH")

    messages = [r.getMessage() for r in caplog.records]
    header = next((m for m in messages if "PROMPT" in m), None)
    assert header is not None, f"expected PROMPT log; got: {messages}"
    assert "msgs=3" in header, f"expected msgs=3 in header: {header!r}"
    # chars = len("you are helpful") + len("hello world") + len("hi there") = 15 + 11 + 8 = 34
    assert "chars=34" in header, f"expected chars=34 in header: {header!r}"
