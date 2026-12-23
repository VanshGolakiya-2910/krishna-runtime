"""
Krishna Runtime — confidence aggregator (Stage 6)
Weighted combination of all stage signals → final route + confidence band.

V1 formula (regex-only, used when SEMANTIC_V2_ENABLED=false):
    final[route] = intent * 0.35 + structure * 0.20 + domain * 0.15
                   + context * 0.05 - conflict_penalty * 0.25

V3 formula (semantic-primary, used when SEMANTIC_V2_ENABLED=true):
    Semantic is always blended as the primary signal — no rescue gate.
    final[route] = semantic * 0.55 + intent * 0.20 + structure * 0.15
                   + domain * 0.05 + context * 0.05 - conflict * 0.20
    GENERAL competes as a first-class route (no special elimination logic).

Confidence bands:
    LOCK   → 1.0   (hard bypass from locks.py)
    HIGH   → >= CONFIDENCE_HIGH   (direct route)
    MEDIUM → >= CONFIDENCE_MEDIUM (route; may validate with embeddings)
    LOW    → below CONFIDENCE_MEDIUM → fallback to GENERAL
"""
from __future__ import annotations

import time

from config.settings import settings
from . import ROUTES
from .trace import RouteTrace, StageResult


def _weights_v1() -> dict[str, float]:
    return {
        "intent":    settings.WEIGHT_V1_INTENT,
        "structure": settings.WEIGHT_V1_STRUCTURE,
        "domain":    settings.WEIGHT_V1_DOMAIN,
        "context":   settings.WEIGHT_V1_CONTEXT,
        "conflict":  settings.WEIGHT_V1_CONFLICT,
    }


def _weights_v3() -> dict[str, float]:
    return {
        "semantic":  settings.WEIGHT_V3_SEMANTIC,
        "intent":    settings.WEIGHT_V3_INTENT,
        "structure": settings.WEIGHT_V3_STRUCTURE,
        "domain":    settings.WEIGHT_V3_DOMAIN,
        "context":   settings.WEIGHT_V3_CONTEXT,
        "conflict":  settings.WEIGHT_V3_CONFLICT,
    }

_SEMANTIC_FLOOR = 0.55
_SEMANTIC_CEIL = 0.80


def _rescale_semantic(raw: float) -> float:
    if raw <= _SEMANTIC_FLOOR:
        return 0.0
    if raw >= _SEMANTIC_CEIL:
        return 1.0
    return (raw - _SEMANTIC_FLOOR) / (_SEMANTIC_CEIL - _SEMANTIC_FLOOR)


def compute_confidence(
    intent_scores:      dict[str, float],
    structure_scores:   dict[str, float],
    domain_scores:      dict[str, float],
    context_scores:     dict[str, float],
    conflict_penalties: dict[str, float],
    lock_route:         str | None,
    confidence_high:    float,
    confidence_medium:  float,
    trace:              RouteTrace,
    semantic_scores:    dict[str, float] | None = None,
) -> tuple[str, float, str]:
    """Returns (route, confidence_score, confidence_band)."""
    t0 = time.perf_counter()

    if lock_route:
        trace.confidence = StageResult(
            scores     = {lock_route: 1.0},
            fired      = "lock bypass",
            latency_ms = round((time.perf_counter() - t0) * 1000, 3),
        )
        return lock_route, 1.0, "LOCK"

    use_semantic = bool(semantic_scores)

    final: dict[str, float] = {}
    for route in ROUTES:
        if use_semantic:
            w = _weights_v3()
            sem_raw = semantic_scores.get(route, 0.0)
            sem_scaled = _rescale_semantic(sem_raw)
            score = (
                sem_scaled                              * w["semantic"]
                + intent_scores.get(route, 0.0)         * w["intent"]
                + structure_scores.get(route, 0.0)      * w["structure"]
                + domain_scores.get(route, 0.0)         * w["domain"]
                + context_scores.get(route, 0.0)        * w["context"]
                - conflict_penalties.get(route, 0.0)    * w["conflict"]
            )
        else:
            w = _weights_v1()
            score = (
                intent_scores.get(route, 0.0)            * w["intent"]
                + structure_scores.get(route, 0.0)       * w["structure"]
                + domain_scores.get(route, 0.0)          * w["domain"]
                + context_scores.get(route, 0.0)         * w["context"]
                - conflict_penalties.get(route, 0.0)     * w["conflict"]
            )
        final[route] = max(0.0, round(score, 4))

    if use_semantic:
        candidate = max(final, key=final.get)
    else:
        non_general = {r: s for r, s in final.items() if r != "GENERAL"}
        candidate = max(non_general, key=non_general.get) if non_general else "GENERAL"

    candidate_score = final.get(candidate, 0.0)

    if candidate_score >= confidence_high:
        route, score, band = candidate, candidate_score, "HIGH"
    elif candidate_score >= confidence_medium:
        route, score, band = candidate, candidate_score, "MEDIUM"
    else:
        if use_semantic:
            route, score, band = candidate, candidate_score, "LOW"
        else:
            general_score = final.get("GENERAL", 0.0)
            route, score, band = "GENERAL", general_score, "LOW"

    if use_semantic:
        mode = "v3_semantic_primary"
    else:
        mode = "v1_regex"
    trace.confidence = StageResult(
        scores     = {r: round(s, 4) for r, s in final.items()},
        fired      = f"winner={route} score={score:.3f} band={band} mode={mode}",
        latency_ms = round((time.perf_counter() - t0) * 1000, 3),
    )
    return route, round(score, 3), band
