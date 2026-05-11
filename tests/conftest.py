from __future__ import annotations

import asyncio
import importlib
from collections.abc import Iterator
from contextlib import asynccontextmanager

import httpx
import pytest

from router.trace import init_buffer
from pipeline.circuit_breaker import init as init_circuit_breaker


@pytest.fixture(autouse=True)
def reset_trace_buffer() -> Iterator[None]:
    init_buffer(100)
    init_circuit_breaker(threshold=5, reset_seconds=60.0)
    yield


@pytest.fixture
def event_loop():
    loop = asyncio.new_event_loop()
    yield loop
    loop.close()


@pytest.fixture
def fresh_main_module():
    import main

    return importlib.reload(main)


@pytest.fixture(autouse=True)
def forbid_unmocked_http(monkeypatch) -> Iterator[None]:
    async def _blocked_async(*args, **kwargs):
        raise AssertionError("Unexpected outbound httpx call in test; mock the client or backend explicitly.")

    @asynccontextmanager
    async def _blocked_stream(*args, **kwargs):
        raise AssertionError("Unexpected outbound httpx stream in test; mock the client or backend explicitly.")
        yield

    monkeypatch.setattr(httpx.AsyncClient, "request", _blocked_async, raising=True)
    monkeypatch.setattr(httpx.AsyncClient, "get", _blocked_async, raising=True)
    monkeypatch.setattr(httpx.AsyncClient, "post", _blocked_async, raising=True)
    monkeypatch.setattr(httpx.AsyncClient, "stream", _blocked_stream, raising=True)
    yield
