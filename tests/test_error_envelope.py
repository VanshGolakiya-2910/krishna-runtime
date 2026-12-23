"""Tests for middleware/error_envelope.py — consistent error responses."""
from __future__ import annotations

import httpx
import pytest
from fastapi.testclient import TestClient

from tests.helpers import FakeAsyncClient, FakeHTTPResponse


def test_unhandled_exception_returns_500_envelope(monkeypatch, fresh_main_module):
    main = fresh_main_module

    class _BrokenClient(FakeAsyncClient):
        async def request(self, *, method, url, content=None, headers=None):
            raise RuntimeError("something broke")

    class _Factory:
        def __init__(self, *a, **kw): pass
        async def __aenter__(self): return _BrokenClient()
        async def __aexit__(self, *a): return False

    monkeypatch.setattr(main.httpx, "AsyncClient", _Factory)

    with TestClient(main.app, raise_server_exceptions=False) as client:
        r = client.get("/api/tags")

    assert r.status_code == 500
    data = r.json()
    assert data["error"] == "Internal server error"
    assert data["type"] == "RuntimeError"
    assert data["detail"] == "An internal error occurred"
    assert data["path"] == "/api/tags"
    assert "request_id" in data


def test_safe_exception_exposes_detail(monkeypatch, fresh_main_module):
    main = fresh_main_module

    class _BrokenClient(FakeAsyncClient):
        async def request(self, *, method, url, content=None, headers=None):
            raise httpx.ConnectError("connection refused to 172.17.0.1:11434")

    class _Factory:
        def __init__(self, *a, **kw): pass
        async def __aenter__(self): return _BrokenClient()
        async def __aexit__(self, *a): return False

    monkeypatch.setattr(main.httpx, "AsyncClient", _Factory)

    with TestClient(main.app, raise_server_exceptions=False) as client:
        r = client.get("/api/tags")

    assert r.status_code == 500
    data = r.json()
    assert data["type"] == "ConnectError"
    assert "connection refused" in data["detail"]


def test_envelope_has_consistent_structure(monkeypatch, fresh_main_module):
    main = fresh_main_module

    class _BrokenClient(FakeAsyncClient):
        async def request(self, *, method, url, content=None, headers=None):
            raise ValueError("bad value")

    class _Factory:
        def __init__(self, *a, **kw): pass
        async def __aenter__(self): return _BrokenClient()
        async def __aexit__(self, *a): return False

    monkeypatch.setattr(main.httpx, "AsyncClient", _Factory)

    with TestClient(main.app, raise_server_exceptions=False) as client:
        r = client.get("/api/tags")

    data = r.json()
    assert {"error", "type", "detail", "path"} <= set(data.keys())
    assert data["path"] == "/api/tags"
