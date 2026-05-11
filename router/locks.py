"""
Krishna Runtime — structural lock engine (Stage 1)
Near-certainty bypass patterns (~99% signal required).
"""
from __future__ import annotations

import logging
import time

from .preprocess import QueryContext
from .trace import RouteTrace, StageResult
from routes import RouteRegistry

log = logging.getLogger("krishna.router.lock")

_LOCKS: list[tuple[str, str, "re.Pattern"]] = []


def _ensure_loaded():
    global _LOCKS
    if not _LOCKS:
        _LOCKS = [
            (defn.name, lp.name, lp.pattern)
            for defn in RouteRegistry.all().values()
            for lp in defn.lock_patterns
        ]


def check_locks(ctx: QueryContext, trace: RouteTrace) -> tuple[str, str] | None:
    """
    Returns (route, lock_name) if a near-certainty structural pattern fires.
    Returns None if no lock applies.
    """
    _ensure_loaded()
    t0 = time.perf_counter()

    for route, name, pattern in _LOCKS:
        if pattern.search(ctx.raw_text):
            trace.lock = StageResult(
                scores     = {route: 1.0},
                fired      = name,
                latency_ms = round((time.perf_counter() - t0) * 1000, 3),
            )
            log.info("lock triggered — pattern=%s route=%s", name, route)
            return route, name

    trace.lock = StageResult(
        fired      = None,
        latency_ms = round((time.perf_counter() - t0) * 1000, 3),
    )
    return None
