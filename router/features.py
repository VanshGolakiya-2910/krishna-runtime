"""Feature vector for the learned router — one definition shared by training and serving.

The learned router replaces the hand-weighted formula in confidence.py with learned weights
over the same evidence: the query embedding plus every per-route score the deterministic
stages already compute. `classify()` builds the vector from the scores it has just
computed; the trainer calls `features_for_body()`, which runs the same stage functions in
the same order. tests/test_learned_router.py checks the two agree.
"""
from __future__ import annotations

import math
from functools import lru_cache

import numpy as np

from .conflicts import compute_conflicts
from .context import compute_context_bias
from .domains import score_domains
from .embeddings import encode
from .intents import score_intents
from .preprocess import QueryContext, preprocess
from .semantic_v2 import score_semantic_v2
from .structure import score_structure
from .trace import RouteTrace

ROUTES = ("CODING", "CREATIVE", "GENERAL", "MATH", "REASONING", "SEARCH", "WEATHER")
SCORE_BLOCKS = ("semantic_v2", "intent", "domain", "structure", "context", "conflict")
FLAGS = ("has_code_block", "has_url", "has_numbers", "has_traceback", "has_math_expr", "has_sql")
EMBEDDING_DIM = 384
FEATURE_DIM = EMBEDDING_DIM + len(SCORE_BLOCKS) * len(ROUTES) + len(FLAGS) + 1


@lru_cache(maxsize=512)
def _embed(text: str) -> tuple[float, ...] | None:
    vec = encode(text)
    if vec is None:
        return None
    vec = np.asarray(vec, dtype=np.float32)
    return tuple(vec / (np.linalg.norm(vec) + 1e-10))


def build_vector(ctx: QueryContext, parts: dict[str, dict[str, float]]) -> np.ndarray | None:
    """parts: block name (SCORE_BLOCKS) → {route: score}. None if embeddings are unavailable."""
    emb = _embed(ctx.cleaned_text)
    if emb is None:
        return None
    vec = np.zeros(FEATURE_DIM, dtype=np.float32)
    vec[:EMBEDDING_DIM] = emb
    i = EMBEDDING_DIM
    for block in SCORE_BLOCKS:
        scores = parts.get(block) or {}
        for route in ROUTES:
            vec[i] = scores.get(route, 0.0)
            i += 1
    for flag in FLAGS:
        vec[i] = float(getattr(ctx, flag))
        i += 1
    vec[i] = math.log1p(ctx.message_length) / 5.0
    return vec


def features_for_body(body: dict, prototypes: dict[str, list[str]], context_window: int = 5) -> tuple[np.ndarray | None, QueryContext]:
    """Run the deterministic stages exactly as classify() does and build the vector."""
    trace = RouteTrace()
    ctx = preprocess(body, trace)
    intent, raw_intent = score_intents(ctx, trace)
    parts = {
        "structure":   score_structure(ctx, trace),
        "semantic_v2": score_semantic_v2(ctx.cleaned_text, prototypes, trace),
        "intent":      intent,
        "domain":      score_domains(ctx, trace),
        "context":     compute_context_bias(body, trace, window_size=context_window),
        "conflict":    compute_conflicts(intent, trace, raw_intent),
    }
    return build_vector(ctx, parts), ctx
