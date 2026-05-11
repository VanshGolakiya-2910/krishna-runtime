"""
Krishna Runtime — cross-encoder reranker (Phase 8)
Fires when top-2 semantic candidates are close (margin < threshold).
Uses fastembed's TextCrossEncoder to see query+document together.
"""
from __future__ import annotations

import logging
import time

from router.trace import RouteTrace, StageResult

log = logging.getLogger("krishna.router.reranker")

_model = None
_prototypes: dict[str, list[str]] = {}


def init(model_name: str = "Xenova/ms-marco-MiniLM-L-6-v2") -> bool:
    global _model
    try:
        from fastembed.rerank.cross_encoder.text_cross_encoder import TextCrossEncoder
        t0 = time.perf_counter()
        _model = TextCrossEncoder(model_name=model_name)
        log.info("reranker: loaded %s in %.1fs", model_name, time.perf_counter() - t0)
        return True
    except ImportError:
        log.warning("reranker: fastembed cross-encoder not available")
        return False
    except Exception as e:
        log.error("reranker: failed to load model — %s", e)
        return False


def is_available() -> bool:
    return _model is not None


def set_prototypes(prototypes: dict[str, list[str]]) -> None:
    global _prototypes
    _prototypes = prototypes


def rerank_top_candidates(
    query: str,
    confidence_scores: dict[str, float],
    trace: RouteTrace,
    margin_threshold: float = 0.10,
) -> tuple[str, float] | None:
    """Rerank when top-2 are close. Returns (winner, new_score) or None if no rerank needed."""
    t0 = time.perf_counter()

    if not _model or not _prototypes:
        return None

    sorted_routes = sorted(confidence_scores.items(), key=lambda x: -x[1])
    if len(sorted_routes) < 2:
        return None

    top_route, top_score = sorted_routes[0]
    second_route, second_score = sorted_routes[1]
    margin = top_score - second_score

    if margin >= margin_threshold:
        trace.reranker = StageResult(
            scores={top_route: top_score, second_route: second_score},
            fired=f"skipped margin={margin:.3f}",
            latency_ms=round((time.perf_counter() - t0) * 1000, 3),
        )
        return None

    top_phrases = _prototypes.get(top_route, [])[:5]
    second_phrases = _prototypes.get(second_route, [])[:5]

    if not top_phrases or not second_phrases:
        return None

    documents = []
    route_labels = []
    for phrase in top_phrases:
        documents.append(phrase)
        route_labels.append(top_route)
    for phrase in second_phrases:
        documents.append(phrase)
        route_labels.append(second_route)

    try:
        scores = list(_model.rerank(query, documents))
    except Exception as e:
        log.warning("reranker: scoring failed — %s", e)
        return None

    top_best = max(scores[:len(top_phrases)])
    second_best = max(scores[len(top_phrases):])

    reranker_margin = abs(float(top_best) - float(second_best))
    if reranker_margin < 0.05:
        latency = round((time.perf_counter() - t0) * 1000, 3)
        trace.reranker = StageResult(
            scores={top_route: float(top_best), second_route: float(second_best)},
            fired=f"abstained reranker_margin={reranker_margin:.3f} latency={latency}ms",
            latency_ms=latency,
        )
        log.debug("reranker: abstained — margin %.3f too low between %s and %s",
                   reranker_margin, top_route, second_route)
        return None

    if second_best > top_best:
        winner = second_route
        winner_score = second_score
    else:
        winner = top_route
        winner_score = top_score

    latency = round((time.perf_counter() - t0) * 1000, 3)
    trace.reranker = StageResult(
        scores={top_route: float(top_best), second_route: float(second_best)},
        fired=f"winner={winner} margin={margin:.3f} latency={latency}ms",
        latency_ms=latency,
    )
    log.debug("reranker: %s vs %s → %s (%.0fms)", top_route, second_route, winner, latency)
    return winner, winner_score
