"""
Krishna Runtime — intent engine (Stage 2)
Intent-first routing: what does the user want DONE?
Verb + object patterns, not domain keywords.
Contributes 35% of final confidence — the dominant signal.
"""
from __future__ import annotations

import time

from . import ROUTES
from .preprocess import QueryContext
from .trace import RouteTrace, StageResult
from routes import RouteRegistry


def _load_signals() -> dict[str, list[tuple[float, "re.Pattern"]]]:
    return {
        defn.name: [(ip.weight, ip.pattern) for ip in defn.intent_patterns]
        for defn in RouteRegistry.all().values()
    }


_SIGNALS: dict[str, list[tuple[float, "re.Pattern"]]] = {}


def _ensure_loaded():
    global _SIGNALS
    if not _SIGNALS:
        _SIGNALS = _load_signals()


def score_intents(
    ctx: QueryContext, trace: RouteTrace
) -> tuple[dict[str, float], dict[str, float]]:
    """
    Returns (normalized, raw) intent scores.
    Normalized: capped at [0, 1] — used for confidence calculation.
    Raw: uncapped accumulation — used by compute_conflicts for tie-breaking.
    """
    _ensure_loaded()
    t0 = time.perf_counter()
    raw: dict[str, float] = {r: 0.0 for r in ROUTES}
    first_fired: dict[str, str] = {}

    for route, signals in _SIGNALS.items():
        for weight, pattern in signals:
            if pattern.search(ctx.cleaned_text):
                raw[route] += weight
                if route not in first_fired:
                    first_fired[route] = pattern.pattern[:60]

    normalized = {r: round(min(1.0, raw[r]), 3) for r in ROUTES}

    best = max(normalized, key=normalized.get)
    trace.intent = StageResult(
        scores     = normalized,
        fired      = first_fired.get(best),
        latency_ms = round((time.perf_counter() - t0) * 1000, 3),
    )
    return normalized, raw
