"""
Krishna Runtime — semantic layer (Stage 7)
Runs only on MEDIUM-confidence queries to resolve ambiguity that regex cannot.
"""
from __future__ import annotations

import logging
import time
from typing import TYPE_CHECKING

from .trace import RouteTrace, StageResult
from routes import RouteRegistry

if TYPE_CHECKING:
    import numpy as np

log = logging.getLogger("krishna.router.semantic")

_AGREE_THRESHOLD = 0.55
_FLIP_THRESHOLD  = 0.60
_FLIP_MARGIN     = 0.15

_DEFAULT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

_model = None
_proto_embeddings: dict = {}
_np = None


def _cosine(a, b) -> float:
    return float(_np.dot(a, b) / (_np.linalg.norm(a) * _np.linalg.norm(b) + 1e-10))


def _load_prototypes() -> dict[str, list[str]]:
    return {
        defn.name: list(defn.prototype_phrases)
        for defn in RouteRegistry.all().values()
        if defn.prototype_phrases
    }


def warmup(model_name: str = _DEFAULT_MODEL) -> bool:
    """Load the ONNX embedding model and pre-compute prototype centroids."""
    global _model, _proto_embeddings, _np

    if _model is not None:
        return True

    try:
        import numpy as np_mod
        from fastembed import TextEmbedding
    except ImportError as exc:
        log.warning(
            "Semantic layer disabled — %s not installed. "
            "Run: pip install fastembed",
            exc.name,
        )
        return False

    _np = np_mod

    log.info("Loading semantic model %s …", model_name)
    t0 = time.perf_counter()

    try:
        _model = TextEmbedding(model_name=model_name)

        prototypes = _load_prototypes()
        for route, texts in prototypes.items():
            embeddings = list(_model.embed(texts))
            _proto_embeddings[route] = _np.mean(embeddings, axis=0)
    except Exception as exc:
        _model = None
        _proto_embeddings = {}
        log.warning(
            "Semantic layer disabled — failed to load model %s: %s",
            model_name,
            exc,
        )
        return False

    elapsed = round((time.perf_counter() - t0) * 1000)
    log.info(
        "Semantic model ready in %d ms — %d routes indexed, model=%s",
        elapsed, len(_proto_embeddings), model_name,
    )
    return True


def score_semantic(text: str, trace: RouteTrace) -> dict[str, float]:
    """Encode query and return cosine similarity to each route's prototype centroid."""
    if _model is None:
        raise RuntimeError("semantic.warmup() must be called before score_semantic()")

    t0 = time.perf_counter()
    query_emb = next(iter(_model.embed([text])))

    scores: dict[str, float] = {}
    for route, proto_emb in _proto_embeddings.items():
        scores[route] = round(max(0.0, _cosine(query_emb, proto_emb)), 3)

    best = max(scores, key=scores.get)
    trace.semantic = StageResult(
        scores     = scores,
        fired      = f"cosine={scores[best]:.3f} → {best}",
        latency_ms = round((time.perf_counter() - t0) * 1000, 3),
    )
    return scores


def apply_semantic_adjustment(
    route:      str,
    confidence: float,
    band:       str,
    sem_scores: dict[str, float],
    trace:      RouteTrace,
) -> tuple[str, float, str]:
    """Given semantic similarity scores, possibly upgrade band or flip route."""
    current_sem   = sem_scores.get(route, 0.0)
    best_route    = max(sem_scores, key=sem_scores.get)
    best_score    = sem_scores[best_route]

    if current_sem >= _AGREE_THRESHOLD:
        log.debug("semantic confirms %s (cos=%.3f) → MEDIUM→HIGH", route, current_sem)
        return route, min(1.0, round(confidence + 0.15, 3)), "HIGH"

    if (
        best_route != route
        and best_score >= _FLIP_THRESHOLD
        and (best_score - current_sem) >= _FLIP_MARGIN
    ):
        log.info(
            "semantic flips route %s→%s (current=%.3f winner=%.3f)",
            route, best_route, current_sem, best_score,
        )
        return best_route, confidence, "MEDIUM"

    return route, confidence, band
