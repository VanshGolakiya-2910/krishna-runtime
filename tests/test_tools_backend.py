from __future__ import annotations

import json

import httpx
import pytest
from fastapi.responses import JSONResponse, StreamingResponse

from tools.builtin import get_weather as weather_mod
from tools.builtin import web_search as search_mod
from pipeline import tools as pipeline_tools
from tests.helpers import FakeHTTPResponse, collect_streaming_body, parse_ndjson_bytes


class _FakeWeatherClient:
    def __init__(self, response: FakeHTTPResponse | Exception):
        self.response = response
        self.calls = []

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc, tb):
        return False

    async def get(self, url, *, params=None, headers=None):
        self.calls.append({"url": url, "params": params, "headers": headers})
        if isinstance(self.response, Exception):
            raise self.response
        return self.response


@pytest.mark.asyncio
async def test_searxng_search_formats_top_results(monkeypatch):
    payload = {
        "results": [
            {"title": "Alpha", "url": "https://a.example", "content": "First result"},
            {"title": "Beta", "url": "https://b.example", "content": "Second result"},
        ]
    }
    fake = _FakeWeatherClient(FakeHTTPResponse(status_code=200, json_data=payload))
    monkeypatch.setattr(search_mod.httpx, "AsyncClient", lambda timeout=10.0: fake)

    result = await search_mod.web_search("oauth device flow")

    assert "[1] **Alpha**" in result
    assert "https://b.example" in result


@pytest.mark.asyncio
async def test_searxng_search_handles_empty_results(monkeypatch):
    fake = _FakeWeatherClient(FakeHTTPResponse(status_code=200, json_data={"results": []}))
    monkeypatch.setattr(search_mod.httpx, "AsyncClient", lambda timeout=10.0: fake)

    assert await search_mod.web_search("nothing to see") == "No results found."


@pytest.mark.asyncio
async def test_searxng_search_handles_http_error(monkeypatch):
    fake = _FakeWeatherClient(FakeHTTPResponse(status_code=500, json_data={}))
    monkeypatch.setattr(search_mod.httpx, "AsyncClient", lambda timeout=10.0: fake)

    with pytest.raises(search_mod.SearchError, match="HTTP 500"):
        await search_mod.web_search("release notes")


@pytest.mark.asyncio
async def test_searxng_search_handles_partial_results(monkeypatch):
    payload = {
        "results": [
            {"title": "", "url": "https://a.example", "content": ""},
            {"url": "https://b.example"},
        ]
    }
    fake = _FakeWeatherClient(FakeHTTPResponse(status_code=200, json_data=payload))
    monkeypatch.setattr(search_mod.httpx, "AsyncClient", lambda timeout=10.0: fake)

    result = await search_mod.web_search("partial")

    assert "https://a.example" in result
    assert "https://b.example" in result


@pytest.mark.asyncio
async def test_searxng_search_surfaces_exception_text(monkeypatch):
    fake = _FakeWeatherClient(RuntimeError("searx exploded"))
    monkeypatch.setattr(search_mod.httpx, "AsyncClient", lambda timeout=10.0: fake)

    with pytest.raises(search_mod.SearchError, match="searx exploded"):
        await search_mod.web_search("release notes")


@pytest.mark.asyncio
async def test_execute_unknown_tool_gracefully():
    from tools.executor import execute
    result = await execute("nope", {"foo": "bar"})
    assert "unknown tool" in result.lower()


@pytest.mark.asyncio
async def test_execute_tool_weather_uses_fallback_message(monkeypatch):
    from tools.executor import execute

    async def fake_fetch(location: str) -> str | None:
        return None

    monkeypatch.setattr(weather_mod, "fetch_weather", fake_fetch)

    result = await execute("get_weather", {"location": "Nowhere"})
    assert result == "Weather data unavailable."


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("endpoint", "stream", "field"),
    [
        ("/api/chat", False, "message"),
        ("/api/chat", True, "message"),
        ("/api/generate", False, "response"),
        ("/api/generate", True, "response"),
    ],
)
async def test_make_direct_response_all_shapes(endpoint, stream, field):
    response = pipeline_tools.make_direct_response("model-x", "hello", endpoint, stream)

    if stream:
        assert isinstance(response, StreamingResponse)
        events = parse_ndjson_bytes(await collect_streaming_body(response))
        if field == "message":
            assert events[0]["message"]["content"] == "hello"
        else:
            assert events[0]["response"] == "hello"
        assert events[-1]["done"] is True
    else:
        assert isinstance(response, JSONResponse)
        payload = json.loads(response.body)
        if field == "message":
            assert payload["message"]["content"] == "hello"
        else:
            assert payload["response"] == "hello"
        assert payload["done"] is True
