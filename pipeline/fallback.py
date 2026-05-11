"""
Krishna Runtime — Phase 5: fallback model chains
When the primary model fails (circuit open, timeout, error),
try the next model in the chain before returning 503.
"""
from __future__ import annotations

import logging

from pipeline.circuit_breaker import get_breaker

log = logging.getLogger("krishna.fallback")


def _build_chain(route: str, preferred_model: str) -> list[str]:
    from config.settings import settings
    from routes.registry import RouteRegistry
    try:
        defn = RouteRegistry.get(route)
    except KeyError:
        return [preferred_model]

    chain = [preferred_model]
    if defn.fallback_model:
        resolved = getattr(settings, defn.fallback_model, defn.fallback_model)
        if resolved != preferred_model:
            chain.append(resolved)
    return chain


def get_available_model(route: str, preferred_model: str) -> str | None:
    breaker = get_breaker()
    chain = _build_chain(route, preferred_model)

    for model in chain:
        if breaker.is_available(model):
            if model != preferred_model:
                log.warning("fallback: %s → %s (circuit open on %s)", route, model, preferred_model)
            return model

    log.error("fallback: all models exhausted for route %s — %s", route, chain)
    return None


def get_next_fallback(route: str, failed_model: str) -> str | None:
    breaker = get_breaker()
    chain = _build_chain(route, failed_model)

    try:
        idx = chain.index(failed_model)
        remaining = chain[idx + 1:]
    except ValueError:
        remaining = chain

    for model in remaining:
        if breaker.is_available(model):
            log.warning("fallback: %s — trying %s after %s failed", route, model, failed_model)
            return model

    return None
