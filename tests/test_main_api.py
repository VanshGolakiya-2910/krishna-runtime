from __future__ import annotations

import httpx
import pytest

from fastapi.responses import JSONResponse
from fastapi.testclient import TestClient

from router.trace import RouteTrace, emit
from pipeline.circuit_breaker import get_breaker
from tests.helpers import FakeAsyncClient, FakeHTTPResponse


def test_chat_endpoint_calls_pipeline(monkeypatch, fresh_main_module):
    main = fresh_main_module
    client_factory_calls = []

    class _Factory:
        def __init__(self, *args, **kwargs):
            client_factory_calls.append({"args": args, "kwargs": kwargs})
            self.client = FakeAsyncClient()

        async def __aenter__(self):
            return self.client

        async def __aexit__(self, exc_type, exc, tb):
            return False

    async def fake_run_pipeline(request, body, ollama, endpoint):
        return JSONResponse({"endpoint": endpoint, "model": body["model"]})

    monkeypatch.setattr(main.httpx, "AsyncClient", _Factory)
    monkeypatch.setattr(main, "run_pipeline", fake_run_pipeline)

    with TestClient(main.app) as client:
        response = client.post("/api/chat", json={"model": "client-model", "messages": [{"role": "user", "content": "hi"}]})

    assert response.status_code == 200
    assert response.json() == {"endpoint": "/api/chat", "model": "client-model"}
    assert client_factory_calls


def test_generate_endpoint_calls_pipeline(monkeypatch, fresh_main_module):
    main = fresh_main_module

    class _Factory:
        async def __aenter__(self):
            return FakeAsyncClient()

        async def __aexit__(self, exc_type, exc, tb):
            return False

        def __init__(self, *args, **kwargs):
            pass

    async def fake_run_pipeline(request, body, ollama, endpoint):
        return JSONResponse({"endpoint": endpoint, "prompt": body["prompt"]})

    monkeypatch.setattr(main.httpx, "AsyncClient", _Factory)
    monkeypatch.setattr(main, "run_pipeline", fake_run_pipeline)

    with TestClient(main.app) as client:
        response = client.post("/api/generate", json={"model": "client-model", "prompt": "hello"})

    assert response.json() == {"endpoint": "/api/generate", "prompt": "hello"}


def test_lifespan_warms_semantic_when_enabled(monkeypatch, fresh_main_module):
    main = fresh_main_module
    calls = {"warmup": 0}

    class _Factory:
        async def __aenter__(self):
            return FakeAsyncClient()

        async def __aexit__(self, exc_type, exc, tb):
            return False

        def __init__(self, *args, **kwargs):
            pass

    monkeypatch.setattr(main.settings, "SEMANTIC_ENABLED", True)
    monkeypatch.setattr(main.semantic, "warmup", lambda model: calls.__setitem__("warmup", calls["warmup"] + 1) or True)
    monkeypatch.setattr(main.httpx, "AsyncClient", _Factory)

    with TestClient(main.app):
        pass

    assert calls["warmup"] == 1


def test_lifespan_warmup_failure_path_still_starts(monkeypatch, fresh_main_module):
    main = fresh_main_module

    class _Factory:
        async def __aenter__(self):
            return FakeAsyncClient()

        async def __aexit__(self, exc_type, exc, tb):
            return False

        def __init__(self, *args, **kwargs):
            pass

    monkeypatch.setattr(main.settings, "SEMANTIC_ENABLED", True)
    monkeypatch.setattr(main.semantic, "warmup", lambda model: False)
    monkeypatch.setattr(main.httpx, "AsyncClient", _Factory)

    with TestClient(main.app) as client:
        response = client.get("/api/krishna/stats")

    assert response.status_code == 200


def test_debug_endpoint_returns_recent_traces(monkeypatch, fresh_main_module):
    main = fresh_main_module

    class _Factory:
        async def __aenter__(self):
            return FakeAsyncClient()

        async def __aexit__(self, exc_type, exc, tb):
            return False

        def __init__(self, *args, **kwargs):
            pass

    monkeypatch.setattr(main.httpx, "AsyncClient", _Factory)

    with TestClient(main.app) as client:
        trace = RouteTrace(final_route="CODING", confidence_band="HIGH", confidence_score=0.9, model="m", method="deterministic")
        emit(trace, 0.0)
        response = client.get("/api/krishna/debug?n=1")

    payload = response.json()
    assert payload["count"] == 1
    assert payload["traces"][0]["final_route"] == "CODING"


def test_stats_endpoint_returns_aggregates(monkeypatch, fresh_main_module):
    main = fresh_main_module

    class _Factory:
        async def __aenter__(self):
            return FakeAsyncClient()

        async def __aexit__(self, exc_type, exc, tb):
            return False

        def __init__(self, *args, **kwargs):
            pass

    monkeypatch.setattr(main.httpx, "AsyncClient", _Factory)

    with TestClient(main.app) as client:
        emit(RouteTrace(final_route="GENERAL", confidence_band="LOW", confidence_score=0.1, model="m", method="deterministic"), 0.0)
        emit(RouteTrace(final_route="SEARCH", confidence_band="HIGH", confidence_score=0.7, model="m", method="deterministic"), 0.0)
        response = client.get("/api/krishna/stats")

    payload = response.json()
    assert payload["total"] == 2
    assert payload["route_counts"]["GENERAL"] == 1
    assert payload["route_counts"]["SEARCH"] == 1


def test_debug_endpoint_empty_buffer(monkeypatch, fresh_main_module):
    main = fresh_main_module

    class _Factory:
        async def __aenter__(self):
            return FakeAsyncClient()

        async def __aexit__(self, exc_type, exc, tb):
            return False

        def __init__(self, *args, **kwargs):
            pass

    monkeypatch.setattr(main.httpx, "AsyncClient", _Factory)

    with TestClient(main.app) as client:
        response = client.get("/api/krishna/debug?n=5")

    assert response.json() == {"count": 0, "traces": []}


def test_debug_endpoint_rejects_out_of_bounds_n(monkeypatch, fresh_main_module):
    main = fresh_main_module

    class _Factory:
        async def __aenter__(self):
            return FakeAsyncClient()

        async def __aexit__(self, exc_type, exc, tb):
            return False

        def __init__(self, *args, **kwargs):
            pass

    monkeypatch.setattr(main.httpx, "AsyncClient", _Factory)

    with TestClient(main.app) as client:
        response = client.get("/api/krishna/debug?n=101")

    assert response.status_code == 422


def test_passthrough_supports_multiple_http_methods(monkeypatch, fresh_main_module):
    main = fresh_main_module
    upstream = FakeAsyncClient(request_response=FakeHTTPResponse(status_code=204, json_data={}, headers={"x-upstream": "1"}))

    class _Factory:
        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            return upstream

        async def __aexit__(self, exc_type, exc, tb):
            return False

    monkeypatch.setattr(main.httpx, "AsyncClient", _Factory)

    with TestClient(main.app) as client:
        for method in ("get", "head", "options", "patch"):
            response = getattr(client, method)("/api/version?verbose=1")
            assert response.status_code == 204

    assert [call["method"] for call in upstream.request_calls] == ["GET", "HEAD", "OPTIONS", "PATCH"]


def test_passthrough_forwards_method_headers_query_and_body(monkeypatch, fresh_main_module):
    main = fresh_main_module
    upstream = FakeAsyncClient(
        request_response=FakeHTTPResponse(
            status_code=202,
            json_data={"proxied": True},
            headers={"x-upstream": "yes", "content-type": "application/json"},
        )
    )

    class _Factory:
        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            return upstream

        async def __aexit__(self, exc_type, exc, tb):
            return False

    monkeypatch.setattr(main.httpx, "AsyncClient", _Factory)

    with TestClient(main.app) as client:
        response = client.post(
            "/api/tags?limit=5",
            content=b'{"hello":"world"}',
            headers={"x-test": "1", "host": "example.test", "content-length": "17"},
        )

    assert response.status_code == 202
    assert response.json() == {"proxied": True}
    call = upstream.request_calls[0]
    assert call["method"] == "POST"
    assert call["url"] == "/api/tags?limit=5"
    assert call["content"] == b'{"hello":"world"}'
    assert call["headers"]["x-test"] == "1"
    lowered = {k.lower(): v for k, v in call["headers"].items()}
    assert "host" not in lowered
    assert "content-length" not in lowered


def test_passthrough_preserves_non_json_text_response(monkeypatch, fresh_main_module):
    main = fresh_main_module
    upstream = FakeAsyncClient(
        request_response=FakeHTTPResponse(
            status_code=200,
            json_data={},
            content=b"plain text upstream",
            headers={"content-type": "text/plain"},
        )
    )

    class _Factory:
        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            return upstream

        async def __aexit__(self, exc_type, exc, tb):
            return False

    monkeypatch.setattr(main.httpx, "AsyncClient", _Factory)

    with TestClient(main.app) as client:
        response = client.get("/api/plain")

    assert response.text == "plain text upstream"
    assert response.headers["content-type"] == "text/plain"


def test_passthrough_preserves_binary_body(monkeypatch, fresh_main_module):
    main = fresh_main_module
    upstream = FakeAsyncClient(
        request_response=FakeHTTPResponse(
            status_code=200,
            json_data={},
            content=b"\x00\x01\x02",
            headers={"content-type": "application/octet-stream"},
        )
    )

    class _Factory:
        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            return upstream

        async def __aexit__(self, exc_type, exc, tb):
            return False

    monkeypatch.setattr(main.httpx, "AsyncClient", _Factory)

    with TestClient(main.app) as client:
        response = client.get("/api/blob")

    assert response.content == b"\x00\x01\x02"
    assert response.headers["content-type"] == "application/octet-stream"


def test_passthrough_bubbles_upstream_exception(monkeypatch, fresh_main_module):
    main = fresh_main_module

    class _BrokenClient(FakeAsyncClient):
        async def request(self, *, method: str, url: str, content=None, headers=None):
            raise httpx.ConnectError("offline")

    class _Factory:
        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            return _BrokenClient()

        async def __aexit__(self, exc_type, exc, tb):
            return False

    monkeypatch.setattr(main.httpx, "AsyncClient", _Factory)

    with TestClient(main.app, raise_server_exceptions=False) as client:
        response = client.get("/api/tags")

    assert response.status_code == 500
    data = response.json()
    assert data["error"] == "Internal server error"
    assert data["type"] == "ConnectError"
    assert "offline" in data["detail"]
    assert data["path"] == "/api/tags"


# ── Health endpoint ──────────────────────────────────────────────────────────

def test_health_ok_when_ollama_up_and_no_circuits_open(monkeypatch, fresh_main_module):
    main = fresh_main_module

    class _HealthyClient(FakeAsyncClient):
        async def get(self, url, **kwargs):
            return FakeHTTPResponse(json_data={"models": [{"name": "llama3.2:3b"}, {"name": "qwen3:8b"}]})

    class _Factory:
        def __init__(self, *a, **kw): pass
        async def __aenter__(self): return _HealthyClient()
        async def __aexit__(self, *a): return False

    monkeypatch.setattr(main.httpx, "AsyncClient", _Factory)

    with TestClient(main.app) as client:
        response = client.get("/api/krishna/health")

    data = response.json()
    assert response.status_code == 200
    assert data["status"] == "ok"
    assert data["checks"]["krishna"]["version"] == "0.3.0"
    assert data["checks"]["ollama"]["status"] == "ok"
    assert data["checks"]["ollama"]["models_loaded"] == 2
    assert data["checks"]["circuit_breaker"]["status"] == "ok"
    assert data["checks"]["circuit_breaker"]["open_circuits"] == []


def test_health_degraded_when_circuit_open(monkeypatch, fresh_main_module):
    main = fresh_main_module

    class _HealthyClient(FakeAsyncClient):
        async def get(self, url, **kwargs):
            return FakeHTTPResponse(json_data={"models": [{"name": "llama3.2:3b"}]})

    class _Factory:
        def __init__(self, *a, **kw): pass
        async def __aenter__(self): return _HealthyClient()
        async def __aexit__(self, *a): return False

    monkeypatch.setattr(main.httpx, "AsyncClient", _Factory)

    with TestClient(main.app) as client:
        breaker = get_breaker()
        for _ in range(5):
            breaker.record_failure("qwen3:8b")
        response = client.get("/api/krishna/health")

    data = response.json()
    assert data["status"] == "degraded"
    assert data["checks"]["ollama"]["status"] == "ok"
    assert data["checks"]["circuit_breaker"]["status"] == "degraded"
    assert "qwen3:8b" in data["checks"]["circuit_breaker"]["open_circuits"]

    breaker.record_success("qwen3:8b")


def test_health_error_when_ollama_unreachable(monkeypatch, fresh_main_module):
    main = fresh_main_module

    class _BrokenClient(FakeAsyncClient):
        async def get(self, url, **kwargs):
            raise httpx.ConnectError("connection refused")

    class _Factory:
        def __init__(self, *a, **kw): pass
        async def __aenter__(self): return _BrokenClient()
        async def __aexit__(self, *a): return False

    monkeypatch.setattr(main.httpx, "AsyncClient", _Factory)

    with TestClient(main.app) as client:
        response = client.get("/api/krishna/health")

    data = response.json()
    assert data["status"] == "error"
    assert data["checks"]["ollama"]["status"] == "error"
    assert "connection refused" in data["checks"]["ollama"]["detail"]


def test_health_error_takes_precedence_over_degraded(monkeypatch, fresh_main_module):
    main = fresh_main_module

    class _BrokenClient(FakeAsyncClient):
        async def get(self, url, **kwargs):
            raise httpx.ConnectError("down")

    class _Factory:
        def __init__(self, *a, **kw): pass
        async def __aenter__(self): return _BrokenClient()
        async def __aexit__(self, *a): return False

    monkeypatch.setattr(main.httpx, "AsyncClient", _Factory)

    with TestClient(main.app) as client:
        breaker = get_breaker()
        for _ in range(5):
            breaker.record_failure("llama3.2:3b")
        response = client.get("/api/krishna/health")

    data = response.json()
    assert data["status"] == "error"

    breaker.record_success("llama3.2:3b")


# ── Tool telemetry endpoint ──────────────────────────────────────────────────

def test_tools_endpoint_lists_registered_tools(monkeypatch, fresh_main_module):
    main = fresh_main_module

    class _Factory:
        def __init__(self, *a, **kw): pass
        async def __aenter__(self): return FakeAsyncClient()
        async def __aexit__(self, *a): return False

    monkeypatch.setattr(main.httpx, "AsyncClient", _Factory)

    with TestClient(main.app) as client:
        response = client.get("/api/krishna/tools")

    data = response.json()
    assert response.status_code == 200
    assert "web_search" in data["registered_tools"]
    assert "get_weather" in data["registered_tools"]
    assert data["registered_tools"]["web_search"]["cacheable"] is True
    assert data["registered_tools"]["get_weather"]["cacheable"] is True
    assert "metrics" in data


# ── Config endpoint ──────────────────────────────────────────────────────────

def test_config_endpoint_returns_routes_and_features(monkeypatch, fresh_main_module):
    main = fresh_main_module

    class _Factory:
        def __init__(self, *a, **kw): pass
        async def __aenter__(self): return FakeAsyncClient()
        async def __aexit__(self, *a): return False

    monkeypatch.setattr(main.httpx, "AsyncClient", _Factory)

    with TestClient(main.app) as client:
        response = client.get("/api/krishna/config")

    data = response.json()
    assert response.status_code == 200
    assert data["version"] == "0.3.0"
    assert "GENERAL" in data["routes"]
    assert "CODING" in data["routes"]
    assert "REASONING" in data["routes"]
    assert "features" in data
    assert "auth" in data["features"]
    assert "interstitials" in data["features"]
    assert "thresholds" in data
    assert data["thresholds"]["confidence_high"] == 0.40
    assert data["thresholds"]["confidence_medium"] == 0.20


def test_config_endpoint_does_not_expose_tokens(monkeypatch, fresh_main_module):
    main = fresh_main_module

    class _Factory:
        def __init__(self, *a, **kw): pass
        async def __aenter__(self): return FakeAsyncClient()
        async def __aexit__(self, *a): return False

    monkeypatch.setattr(main.httpx, "AsyncClient", _Factory)
    monkeypatch.setattr(main.settings, "AUTH_TOKEN", "super-secret")
    monkeypatch.setattr(main.settings, "ADMIN_TOKEN", "admin-secret")

    with TestClient(main.app) as client:
        response = client.get("/api/krishna/config")

    raw = response.text
    assert "super-secret" not in raw
    assert "admin-secret" not in raw
    assert "OLLAMA_BASE_URL" not in raw
    assert "SEARXNG" not in raw
