"""
Krishna Runtime — Phase 5: per-route timeout configuration
Different routes have radically different expected latencies.
A 1b WEATHER model should not share a timeout with an 8b REASONING model.
"""
from __future__ import annotations

from dataclasses import dataclass

import httpx


@dataclass(frozen=True)
class TimeoutConfig:
    connect: float
    inference: float
    tool_call: float

    def as_httpx(self) -> httpx.Timeout:
        return httpx.Timeout(
            connect=self.connect,
            read=self.inference,
            write=10.0,
            pool=10.0,
        )


def get_timeout(route: str) -> TimeoutConfig:
    from config.settings import settings
    from routes.registry import RouteRegistry

    override_key = f"TIMEOUT_{route}"
    override_val = getattr(settings, override_key, None)

    try:
        defn = RouteRegistry.get(route)
        base_inference = defn.timeout_seconds
    except KeyError:
        base_inference = 30.0

    inference = override_val if override_val is not None else base_inference

    return TimeoutConfig(
        connect=3.0,
        inference=inference,
        tool_call=10.0,
    )
