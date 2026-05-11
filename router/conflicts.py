"""
Krishna Runtime — conflict resolver (Stage 5)
Dominant intent suppresses competing signals from other stages.
"""
from __future__ import annotations

import time

from .trace import RouteTrace, StageResult
from routes import RouteRegistry

_SUPPRESSION: dict[str, dict[str, float]] = {}
_MIN_DOMINANT_SCORE = 0.15


def _ensure_loaded():
    global _SUPPRESSION
    if not _SUPPRESSION:
        _SUPPRESSION = {
            defn.name: dict(defn.suppresses)
            for defn in RouteRegistry.all().values()
            if defn.suppresses
        }


def compute_conflicts(
    intent_scores: dict[str, float],
    trace: RouteTrace,
    raw_intent_scores: dict[str, float] | None = None,
) -> dict[str, float]:
    """
    Returns conflict penalties per route in [0, 1].
    confidence.py subtracts these * 0.25 from each route's final score.
    """
    _ensure_loaded()
    t0 = time.perf_counter()
    penalties: dict[str, float] = {r: 0.0 for r in intent_scores}

    scores_for_dominance = raw_intent_scores if raw_intent_scores is not None else intent_scores
    dominant       = max(scores_for_dominance, key=scores_for_dominance.get)
    dominant_score = intent_scores[dominant]

    if dominant_score < _MIN_DOMINANT_SCORE or dominant not in _SUPPRESSION:
        trace.conflict = StageResult(
            scores     = penalties,
            latency_ms = round((time.perf_counter() - t0) * 1000, 3),
        )
        return penalties

    fired: list[str] = []
    for route, factor in _SUPPRESSION[dominant].items():
        penalty = round(min(1.0, factor * dominant_score), 3)
        penalties[route] = penalty
        if penalty > 0.05:
            fired.append(f"{dominant}→{route}:{penalty:.2f}")

    trace.conflict = StageResult(
        scores     = penalties,
        fired      = "; ".join(fired) if fired else None,
        latency_ms = round((time.perf_counter() - t0) * 1000, 3),
    )
    return penalties
