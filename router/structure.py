"""
Krishna Runtime — structural evidence scorer (Stage 1.5)
Converts preprocess structural flags into soft per-route confidence scores.
"""
from __future__ import annotations

import logging
import time

from .preprocess import QueryContext
from .trace import RouteTrace, StageResult
from routes import RouteRegistry

log = logging.getLogger("krishna.router.structure")

_SIGNAL_MAP: dict[str, list[tuple[str, float]]] = {}


def _ensure_loaded():
    global _SIGNAL_MAP
    if not _SIGNAL_MAP:
        inverted: dict[str, list[tuple[str, float]]] = {}
        for defn in RouteRegistry.all().values():
            for flag_name, weight in defn.structure_signals.items():
                inverted.setdefault(flag_name, []).append((defn.name, weight))
        _SIGNAL_MAP = inverted


def score_structure(ctx: QueryContext, trace: RouteTrace) -> dict[str, float]:
    """
    Produce per-route scores from structural flags in QueryContext.
    Returns dict mapping route names to scores in [0, 1].
    """
    _ensure_loaded()
    t0 = time.perf_counter()
    scores: dict[str, float] = {}

    fired: list[str] = []
    for flag_name, route_weights in _SIGNAL_MAP.items():
        if getattr(ctx, flag_name, False):
            fired.append(flag_name)
            for route, weight in route_weights:
                scores[route] = max(scores.get(route, 0.0), weight)

    trace.structure = StageResult(
        scores=scores,
        fired=",".join(fired) if fired else None,
        latency_ms=round((time.perf_counter() - t0) * 1000, 3),
    )
    return scores
