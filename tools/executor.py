"""Tool executor — dispatch, timeout, retry, caching, telemetry."""
from __future__ import annotations

import asyncio
import json
import logging
import time
from dataclasses import dataclass

from tools.registry import ToolRegistry
from tools.cache import ToolCache

log = logging.getLogger("krishna.tools.executor")


@dataclass
class ToolMetrics:
    calls: int = 0
    successes: int = 0
    failures: int = 0
    cache_hits: int = 0
    total_latency_ms: float = 0.0

    @property
    def avg_latency_ms(self) -> float:
        return self.total_latency_ms / self.calls if self.calls else 0.0

    @property
    def error_rate(self) -> float:
        return self.failures / self.calls if self.calls else 0.0


_metrics: dict[str, ToolMetrics] = {}
_cache = ToolCache()


def get_metrics() -> dict[str, dict]:
    return {
        name: {
            "calls": m.calls,
            "successes": m.successes,
            "failures": m.failures,
            "cache_hits": m.cache_hits,
            "avg_latency_ms": round(m.avg_latency_ms, 1),
            "error_rate": round(m.error_rate, 3),
        }
        for name, m in _metrics.items()
    }


def reset_metrics() -> None:
    _metrics.clear()
    _cache.clear()


async def execute(tool_name: str, arguments: dict | str) -> str:
    if isinstance(arguments, str):
        try:
            arguments = json.loads(arguments)
        except Exception:
            arguments = {}

    defn = ToolRegistry.get(tool_name)
    if defn is None:
        log.warning("executor: unknown tool %s", tool_name)
        return f"Error: unknown tool '{tool_name}'"

    metrics = _metrics.setdefault(tool_name, ToolMetrics())
    metrics.calls += 1

    if defn.cacheable:
        cached = _cache.get(tool_name, arguments)
        if cached is not None:
            metrics.cache_hits += 1
            metrics.successes += 1
            log.debug("executor: cache hit for %s", tool_name)
            return cached

    last_error = None
    attempts = 1 + (defn.max_retries if defn.retryable else 0)
    t0 = time.perf_counter()

    for attempt in range(attempts):
        t0 = time.perf_counter()
        try:
            result = await asyncio.wait_for(
                defn.handler(**arguments),
                timeout=defn.timeout,
            )
            latency = (time.perf_counter() - t0) * 1000
            metrics.total_latency_ms += latency
            metrics.successes += 1

            if defn.cacheable:
                _cache.set(tool_name, arguments, result, ttl=defn.cache_ttl)

            log.info("executor: %s succeeded in %.0fms (attempt %d)", tool_name, latency, attempt + 1)
            return result

        except asyncio.TimeoutError:
            last_error = f"timeout after {defn.timeout}s"
            log.warning("executor: %s timed out (attempt %d/%d)", tool_name, attempt + 1, attempts)
        except Exception as e:
            last_error = str(e)
            log.warning("executor: %s failed (attempt %d/%d) — %s", tool_name, attempt + 1, attempts, e)

    metrics.failures += 1
    metrics.total_latency_ms += (time.perf_counter() - t0) * 1000
    return f"Error: {tool_name} failed after {attempts} attempts — {last_error}"
