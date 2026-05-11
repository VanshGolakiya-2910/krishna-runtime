"""
Krishna Runtime — context engine (Stage 4)
Conversational momentum as a soft bias — never overrides strong evidence.
Contributes 5% of final confidence.
"""
from __future__ import annotations

import time

from . import ROUTES
from .trace import RouteTrace, StageResult
from routes import RouteRegistry

_QUICK: dict[str, set[str]] = {}


def _ensure_loaded():
    global _QUICK
    if not _QUICK:
        _QUICK = {
            defn.name: set(defn.context_keywords)
            for defn in RouteRegistry.all().values()
        }


def _extract_text(msg: dict) -> str:
    content = msg.get("content", "")
    if isinstance(content, str):
        return content.lower()
    if isinstance(content, list):
        return " ".join(
            p.get("text", "") for p in content if p.get("type") == "text"
        ).lower()
    return ""


def _quick_classify(text: str) -> str:
    """Lightweight route guess for a single historical message."""
    _ensure_loaded()
    scores: dict[str, int] = {r: 0 for r in ROUTES}
    for route, keywords in _QUICK.items():
        scores[route] = sum(1 for kw in keywords if kw in text)
    best = max(scores, key=scores.get)
    return best if scores[best] > 0 else "GENERAL"


def compute_context_bias(body: dict, trace: RouteTrace, window_size: int = 5) -> dict[str, float]:
    """
    Scans the last N user messages (excluding the current one) for topic signals.
    More recent messages carry higher weight (exponential decay: 1.0, 0.5, 0.25 …).
    """
    t0 = time.perf_counter()
    scores: dict[str, float] = {r: 0.0 for r in ROUTES}

    messages  = body.get("messages", [])
    user_msgs = [m for m in messages if m.get("role") == "user"]
    history   = user_msgs[:-1]

    if not history:
        trace.context_bias = StageResult(
            scores     = scores,
            latency_ms = round((time.perf_counter() - t0) * 1000, 3),
        )
        return scores

    window = history[-window_size:]

    for i, msg in enumerate(reversed(window)):
        weight = 1.0 / (2 ** i)
        text   = _extract_text(msg)
        route  = _quick_classify(text)
        scores[route] += weight

    total = sum(scores.values())
    if total > 0:
        scores = {r: round(v / total, 3) for r, v in scores.items()}

    dominant = max(scores, key=scores.get)
    trace.context_bias = StageResult(
        scores     = scores,
        fired      = f"momentum→{dominant}" if scores[dominant] > 0.4 else None,
        latency_ms = round((time.perf_counter() - t0) * 1000, 3),
    )
    return scores
