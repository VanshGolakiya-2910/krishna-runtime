"""Tests for middleware/response_metadata.py — X-Krishna-* headers."""
from __future__ import annotations

import pytest
from fastapi.responses import JSONResponse
from fastapi.testclient import TestClient

from tests.helpers import FakeAsyncClient


def test_inference_response_has_krishna_headers(monkeypatch, fresh_main_module):
    main = fresh_main_module

    class _Factory:
        def __init__(self, *a, **kw): pass
        async def __aenter__(self): return FakeAsyncClient()
        async def __aexit__(self, *a): return False

    async def fake_run_pipeline(request, body, ollama, endpoint):
        from router.planner import ExecutionPlan
        request.state.krishna_plan = ExecutionPlan(
            route="CODING", confidence=0.85, confidence_band="HIGH",
            model="qwen2.5-coder:3b", temperature=0.2, system_prompt=None,
            memory_mode="standard", method="deterministic", think=None, scores={},
        )
        return JSONResponse({"message": {"role": "assistant", "content": "hello"}})

    monkeypatch.setattr(main.httpx, "AsyncClient", _Factory)
    monkeypatch.setattr(main, "run_pipeline", fake_run_pipeline)

    with TestClient(main.app) as client:
        r = client.post("/api/chat", json={"model": "x", "messages": [{"role": "user", "content": "hi"}]})

    assert r.status_code == 200
    assert r.headers["X-Krishna-Route"] == "CODING"
    assert r.headers["X-Krishna-Band"] == "HIGH"
    assert r.headers["X-Krishna-Model"] == "qwen2.5-coder:3b"
    assert r.headers["X-Krishna-Confidence"] == "0.850"
    assert r.headers["X-Krishna-Method"] == "deterministic"


def test_non_inference_response_has_no_krishna_headers(monkeypatch, fresh_main_module):
    main = fresh_main_module

    class _Factory:
        def __init__(self, *a, **kw): pass
        async def __aenter__(self): return FakeAsyncClient()
        async def __aexit__(self, *a): return False

    monkeypatch.setattr(main.httpx, "AsyncClient", _Factory)

    with TestClient(main.app) as client:
        r = client.get("/api/krishna/stats")

    assert "X-Krishna-Route" not in r.headers


def test_no_headers_when_plan_not_set(monkeypatch, fresh_main_module):
    main = fresh_main_module

    class _Factory:
        def __init__(self, *a, **kw): pass
        async def __aenter__(self): return FakeAsyncClient()
        async def __aexit__(self, *a): return False

    async def fake_run_pipeline(request, body, ollama, endpoint):
        return JSONResponse({"message": {"role": "assistant", "content": "hello"}})

    monkeypatch.setattr(main.httpx, "AsyncClient", _Factory)
    monkeypatch.setattr(main, "run_pipeline", fake_run_pipeline)

    with TestClient(main.app) as client:
        r = client.post("/api/chat", json={"model": "x", "messages": [{"role": "user", "content": "hi"}]})

    assert r.status_code == 200
    assert "X-Krishna-Route" not in r.headers
