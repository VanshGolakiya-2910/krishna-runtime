"""
Krishna Runtime — domain engine (Stage 3)
Classifies subject area. Secondary to intent — domain alone cannot route.
Contributes 15% of final confidence.
"""
from __future__ import annotations

import re
import time

from . import ROUTES
from .preprocess import QueryContext
from .trace import RouteTrace, StageResult
from routes import RouteRegistry

_SOFT_CAP = 3.0

_COMPILED_TERMS: dict[str, list[re.Pattern]] = {}


def _ensure_loaded():
    global _COMPILED_TERMS
    if not _COMPILED_TERMS:
        _COMPILED_TERMS = {
            defn.name: [re.compile(r"\b" + re.escape(t) + r"\b") for t in defn.domain_terms]
            for defn in RouteRegistry.all().values()
        }


def score_domains(ctx: QueryContext, trace: RouteTrace) -> dict[str, float]:
    """Returns per-route domain scores normalized to [0, 1]."""
    _ensure_loaded()
    t0 = time.perf_counter()
    raw: dict[str, float] = {r: 0.0 for r in ROUTES}

    text = ctx.cleaned_text
    for route, patterns in _COMPILED_TERMS.items():
        raw[route] = float(sum(1 for p in patterns if p.search(text)))

    normalized = {r: round(min(1.0, raw[r] / _SOFT_CAP), 3) for r in ROUTES}

    best = max(normalized, key=normalized.get)
    trace.domain = StageResult(
        scores     = normalized,
        fired      = f"{int(raw[best])} term(s) matched → {best}" if raw[best] > 0 else None,
        latency_ms = round((time.perf_counter() - t0) * 1000, 3),
    )
    return normalized
