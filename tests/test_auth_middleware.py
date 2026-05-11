"""Tests for middleware/auth.py — static-token authentication."""
from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from config.settings import settings
from tests.helpers import FakeAsyncClient


def test_auth_disabled_allows_all(monkeypatch, fresh_main_module):
    main = fresh_main_module

    class _Factory:
        def __init__(self, *a, **kw): pass
        async def __aenter__(self): return FakeAsyncClient()
        async def __aexit__(self, *a): return False

    monkeypatch.setattr(main.httpx, "AsyncClient", _Factory)
    monkeypatch.setattr(main.settings, "AUTH_ENABLED", False)

    with TestClient(main.app) as client:
        r = client.get("/api/krishna/health")
        assert r.status_code == 200
        r = client.get("/api/krishna/stats")
        assert r.status_code == 200


def test_auth_blocks_without_token(monkeypatch, fresh_main_module):
    main = fresh_main_module
    from fastapi.responses import JSONResponse

    class _Factory:
        def __init__(self, *a, **kw): pass
        async def __aenter__(self): return FakeAsyncClient()
        async def __aexit__(self, *a): return False

    async def fake_run_pipeline(request, body, ollama, endpoint):
        return JSONResponse({"ok": True})

    monkeypatch.setattr(main.httpx, "AsyncClient", _Factory)
    monkeypatch.setattr(main, "run_pipeline", fake_run_pipeline)
    monkeypatch.setattr(main.settings, "AUTH_ENABLED", True)
    monkeypatch.setattr(main.settings, "AUTH_TOKEN", "test-token-123")

    with TestClient(main.app, raise_server_exceptions=False) as client:
        r = client.post("/api/chat", json={"model": "x", "messages": [{"role": "user", "content": "hi"}]})
        assert r.status_code == 401


def test_auth_allows_with_valid_token(monkeypatch, fresh_main_module):
    main = fresh_main_module
    from fastapi.responses import JSONResponse

    class _Factory:
        def __init__(self, *a, **kw): pass
        async def __aenter__(self): return FakeAsyncClient()
        async def __aexit__(self, *a): return False

    async def fake_run_pipeline(request, body, ollama, endpoint):
        return JSONResponse({"ok": True})

    monkeypatch.setattr(main.httpx, "AsyncClient", _Factory)
    monkeypatch.setattr(main, "run_pipeline", fake_run_pipeline)
    monkeypatch.setattr(main.settings, "AUTH_ENABLED", True)
    monkeypatch.setattr(main.settings, "AUTH_TOKEN", "test-token-123")

    with TestClient(main.app) as client:
        r = client.post(
            "/api/chat",
            json={"model": "x", "messages": [{"role": "user", "content": "hi"}]},
            headers={"Authorization": "Bearer test-token-123"},
        )
        assert r.status_code == 200


def test_auth_rejects_wrong_token(monkeypatch, fresh_main_module):
    main = fresh_main_module
    from fastapi.responses import JSONResponse

    class _Factory:
        def __init__(self, *a, **kw): pass
        async def __aenter__(self): return FakeAsyncClient()
        async def __aexit__(self, *a): return False

    async def fake_run_pipeline(request, body, ollama, endpoint):
        return JSONResponse({"ok": True})

    monkeypatch.setattr(main.httpx, "AsyncClient", _Factory)
    monkeypatch.setattr(main, "run_pipeline", fake_run_pipeline)
    monkeypatch.setattr(main.settings, "AUTH_ENABLED", True)
    monkeypatch.setattr(main.settings, "AUTH_TOKEN", "test-token-123")

    with TestClient(main.app, raise_server_exceptions=False) as client:
        r = client.post(
            "/api/chat",
            json={"model": "x", "messages": [{"role": "user", "content": "hi"}]},
            headers={"Authorization": "Bearer wrong-token"},
        )
        assert r.status_code == 401


def test_health_always_public(monkeypatch, fresh_main_module):
    main = fresh_main_module

    class _HealthyClient(FakeAsyncClient):
        async def get(self, url, **kwargs):
            from tests.helpers import FakeHTTPResponse
            return FakeHTTPResponse(json_data={"models": []})

    class _Factory:
        def __init__(self, *a, **kw): pass
        async def __aenter__(self): return _HealthyClient()
        async def __aexit__(self, *a): return False

    monkeypatch.setattr(main.httpx, "AsyncClient", _Factory)
    monkeypatch.setattr(main.settings, "AUTH_ENABLED", True)
    monkeypatch.setattr(main.settings, "AUTH_TOKEN", "secret")

    with TestClient(main.app) as client:
        r = client.get("/api/krishna/health")
        assert r.status_code == 200


def test_admin_token_required_for_admin_paths(monkeypatch, fresh_main_module):
    main = fresh_main_module

    class _Factory:
        def __init__(self, *a, **kw): pass
        async def __aenter__(self): return FakeAsyncClient()
        async def __aexit__(self, *a): return False

    monkeypatch.setattr(main.httpx, "AsyncClient", _Factory)
    monkeypatch.setattr(main.settings, "AUTH_ENABLED", True)
    monkeypatch.setattr(main.settings, "AUTH_TOKEN", "user-token")
    monkeypatch.setattr(main.settings, "ADMIN_TOKEN", "admin-token")

    with TestClient(main.app, raise_server_exceptions=False) as client:
        r = client.get("/api/krishna/debug?n=1", headers={"Authorization": "Bearer user-token"})
        assert r.status_code == 403

        r = client.get("/api/krishna/debug?n=1", headers={"Authorization": "Bearer admin-token"})
        assert r.status_code == 200


def test_admin_open_when_no_admin_token_configured(monkeypatch, fresh_main_module):
    main = fresh_main_module

    class _Factory:
        def __init__(self, *a, **kw): pass
        async def __aenter__(self): return FakeAsyncClient()
        async def __aexit__(self, *a): return False

    monkeypatch.setattr(main.httpx, "AsyncClient", _Factory)
    monkeypatch.setattr(main.settings, "AUTH_ENABLED", True)
    monkeypatch.setattr(main.settings, "AUTH_TOKEN", "user-token")
    monkeypatch.setattr(main.settings, "ADMIN_TOKEN", "")

    with TestClient(main.app) as client:
        r = client.get("/api/krishna/debug?n=1")
        assert r.status_code == 200
