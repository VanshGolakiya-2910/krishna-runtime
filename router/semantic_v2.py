"""
Krishna Runtime — semantic scoring v2 (Phase 4)
Cosine similarity between query embedding and route prototype centroids.
Primary scoring signal when SEMANTIC_V2_ENABLED=true.
"""
from __future__ import annotations

import logging
import time

import numpy as np

from router.embeddings import encode, build_prototype_centroids, is_available
from router.trace import RouteTrace, StageResult

log = logging.getLogger("krishna.router.semantic_v2")


def score_semantic_v2(
    query_text: str,
    prototypes: dict[str, list[str]],
    trace: RouteTrace,
) -> dict[str, float]:
    t0 = time.perf_counter()

    if not is_available():
        trace.semantic_v2 = StageResult(
            scores={}, fired="disabled",
            latency_ms=round((time.perf_counter() - t0) * 1000, 3),
        )
        return {}

    query_vec = encode(query_text)
    if query_vec is None:
        return {}

    centroids = build_prototype_centroids(prototypes)
    query_norm = query_vec / (np.linalg.norm(query_vec) + 1e-10)

    raw_scores: dict[str, float] = {}
    for route, centroid in centroids.items():
        similarity = float(np.dot(query_norm, centroid))
        raw_scores[route] = max(0.0, similarity)

    if not raw_scores:
        return {}

    scores = {r: round(s, 4) for r, s in raw_scores.items()}

    best = max(scores, key=scores.get) if scores else "none"
    trace.semantic_v2 = StageResult(
        scores=scores,
        fired=f"top={best} raw={raw_scores.get(best, 0):.3f}",
        latency_ms=round((time.perf_counter() - t0) * 1000, 3),
    )
    return scores
