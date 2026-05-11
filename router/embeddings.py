"""
Krishna Runtime — embedding engine (Phase 4)
Manages fastembed model lifecycle and provides encode/centroid interface.
"""
from __future__ import annotations

import logging
import time

import numpy as np

log = logging.getLogger("krishna.router.embeddings")

_model = None
_prototype_cache: dict[str, np.ndarray] = {}


def init(model_name: str = "BAAI/bge-small-en-v1.5") -> bool:
    global _model
    try:
        from fastembed import TextEmbedding
        t0 = time.perf_counter()
        _model = TextEmbedding(model_name=model_name)
        log.info("embeddings: loaded %s in %.1fs", model_name, time.perf_counter() - t0)
        return True
    except ImportError:
        log.warning("embeddings: fastembed not installed — semantic_v2 disabled")
        return False
    except Exception as e:
        log.error("embeddings: failed to load model — %s", e)
        return False


def is_available() -> bool:
    return _model is not None


def encode(text: str) -> np.ndarray | None:
    if _model is None:
        return None
    return next(iter(_model.embed([text])))


def encode_batch(texts: list[str]) -> list[np.ndarray]:
    if _model is None:
        return []
    return list(_model.embed(texts))


def build_prototype_centroids(prototypes: dict[str, list[str]]) -> dict[str, np.ndarray]:
    global _prototype_cache
    if _prototype_cache:
        return _prototype_cache

    for route, phrases in prototypes.items():
        if not phrases:
            continue
        vecs = encode_batch(phrases)
        if vecs:
            centroid = np.mean(vecs, axis=0)
            norm = np.linalg.norm(centroid)
            if norm > 0:
                centroid = centroid / norm
            _prototype_cache[route] = centroid

    log.info("embeddings: built centroids for %d routes", len(_prototype_cache))
    return _prototype_cache


def reset():
    global _model, _prototype_cache
    _model = None
    _prototype_cache = {}
