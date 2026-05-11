"""Tests for tools/executor.py — dispatch, retry, cache, telemetry."""
from __future__ import annotations

import asyncio

import pytest

from tools.registry import ToolDefinition, ToolRegistry
from tools.executor import execute, get_metrics, reset_metrics


@pytest.fixture(autouse=True)
def clean_metrics():
    reset_metrics()
    yield
    reset_metrics()


async def _echo(**kwargs):
    return f"echo:{kwargs}"


async def _failing(**kwargs):
    raise RuntimeError("boom")


async def _slow(**kwargs):
    await asyncio.sleep(5)
    return "done"


def _register_temp(defn: ToolDefinition):
    ToolRegistry.register(defn)
    return defn


@pytest.fixture
def echo_tool():
    defn = _register_temp(ToolDefinition(
        name="_test_echo", description="echo", parameters={}, handler=_echo,
        cacheable=False, retryable=False, timeout=5.0,
    ))
    yield defn
    ToolRegistry._tools.pop("_test_echo", None)


@pytest.fixture
def cached_tool():
    defn = _register_temp(ToolDefinition(
        name="_test_cached", description="cached", parameters={}, handler=_echo,
        cacheable=True, cache_ttl=300, retryable=False, timeout=5.0,
    ))
    yield defn
    ToolRegistry._tools.pop("_test_cached", None)


@pytest.fixture
def failing_tool():
    defn = _register_temp(ToolDefinition(
        name="_test_fail", description="fail", parameters={}, handler=_failing,
        cacheable=False, retryable=True, max_retries=2, timeout=5.0,
    ))
    yield defn
    ToolRegistry._tools.pop("_test_fail", None)


@pytest.fixture
def timeout_tool():
    defn = _register_temp(ToolDefinition(
        name="_test_timeout", description="slow", parameters={}, handler=_slow,
        cacheable=False, retryable=False, timeout=0.01,
    ))
    yield defn
    ToolRegistry._tools.pop("_test_timeout", None)


class TestExecute:
    @pytest.mark.asyncio
    async def test_basic_execution(self, echo_tool):
        result = await execute("_test_echo", {"key": "val"})
        assert "key" in result
        assert "val" in result

    @pytest.mark.asyncio
    async def test_unknown_tool_returns_error(self):
        result = await execute("_nonexistent_tool_xyz", {})
        assert "unknown tool" in result.lower()

    @pytest.mark.asyncio
    async def test_json_string_arguments(self, echo_tool):
        result = await execute("_test_echo", '{"key": "from_json"}')
        assert "from_json" in result

    @pytest.mark.asyncio
    async def test_malformed_json_arguments(self, echo_tool):
        result = await execute("_test_echo", "{bad json")
        assert "echo:" in result

    @pytest.mark.asyncio
    async def test_timeout(self, timeout_tool):
        result = await execute("_test_timeout", {})
        assert "timeout" in result.lower()

    @pytest.mark.asyncio
    async def test_retry_on_failure(self, failing_tool):
        result = await execute("_test_fail", {})
        assert "failed after 3 attempts" in result
        assert "boom" in result

    @pytest.mark.asyncio
    async def test_no_retry_when_disabled(self):
        defn = _register_temp(ToolDefinition(
            name="_test_noretry", description="noretry", parameters={}, handler=_failing,
            retryable=False, timeout=5.0,
        ))
        try:
            result = await execute("_test_noretry", {})
            assert "failed after 1 attempts" in result
        finally:
            ToolRegistry._tools.pop("_test_noretry", None)


class TestCache:
    @pytest.mark.asyncio
    async def test_cache_hit(self, cached_tool):
        r1 = await execute("_test_cached", {"q": "same"})
        r2 = await execute("_test_cached", {"q": "same"})
        assert r1 == r2
        metrics = get_metrics()["_test_cached"]
        assert metrics["cache_hits"] == 1
        assert metrics["calls"] == 2

    @pytest.mark.asyncio
    async def test_cache_miss_on_different_args(self, cached_tool):
        await execute("_test_cached", {"q": "a"})
        await execute("_test_cached", {"q": "b"})
        metrics = get_metrics()["_test_cached"]
        assert metrics["cache_hits"] == 0
        assert metrics["calls"] == 2


class TestMetrics:
    @pytest.mark.asyncio
    async def test_success_metrics(self, echo_tool):
        await execute("_test_echo", {})
        await execute("_test_echo", {})
        m = get_metrics()["_test_echo"]
        assert m["calls"] == 2
        assert m["successes"] == 2
        assert m["failures"] == 0
        assert m["error_rate"] == 0.0
        assert m["avg_latency_ms"] >= 0

    @pytest.mark.asyncio
    async def test_failure_metrics(self, failing_tool):
        await execute("_test_fail", {})
        m = get_metrics()["_test_fail"]
        assert m["calls"] == 1
        assert m["failures"] == 1
        assert m["error_rate"] == 1.0

    @pytest.mark.asyncio
    async def test_reset_metrics(self, echo_tool):
        await execute("_test_echo", {})
        assert get_metrics()
        reset_metrics()
        assert get_metrics() == {}
