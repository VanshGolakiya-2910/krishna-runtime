"""
Krishna Runtime — LLM classifier (Phase 4)
Rescues LOW-band queries by asking a small LLM to classify them.
Uses httpx.AsyncClient so classify() never blocks the event loop.
Only fires when LLM_CLASSIFIER_ENABLED=true and band is LOW or MEDIUM.
"""
from __future__ import annotations

import logging
import time

import httpx

from router.trace import RouteTrace, StageResult

log = logging.getLogger("krishna.router.llm_classifier")

_VALID_ROUTES = {"CODING", "MATH", "CREATIVE", "REASONING", "SEARCH", "WEATHER", "GENERAL"}

_SYSTEM_PROMPT = (
    "You are a query classifier. Given a user query, classify it into exactly one category.\n\n"
    "Categories:\n"
    "- CODING: programming, debugging, code generation, technical implementation\n"
    "- MATH: calculations, equations, mathematical proofs, unit conversions\n"
    "- CREATIVE: writing, stories, poems, letters, brainstorming, content creation\n"
    "- REASONING: analysis, comparisons, tradeoffs, architecture decisions, explanations of complex topics\n"
    "- SEARCH: questions about current events, recent news, live data, lookups\n"
    "- WEATHER: weather queries for any location\n"
    "- GENERAL: greetings, simple questions, anything that doesn't fit above\n\n"
    "Respond with ONLY the category name, nothing else."
)

_client: httpx.AsyncClient | None = None
_ollama_url: str | None = None


def init(ollama_base: str = "http://172.17.0.1:11434") -> None:
    global _client, _ollama_url
    _ollama_url = f"{ollama_base}/api/generate"
    _client = httpx.AsyncClient(timeout=5.0)
    log.info("llm_classifier: ready at %s", _ollama_url)


def is_available() -> bool:
    return _client is not None and _ollama_url is not None


async def classify_low(
    query_text: str,
    model: str,
    trace: RouteTrace,
    current_route: str = "GENERAL",
    current_band: str = "LOW",
) -> tuple[str, float] | None:
    """Classify uncertain queries via LLM.

    LOW band:    rescue → use LLM route at 0.35, promote to MEDIUM
    MEDIUM band: verify → if LLM agrees, boost to 0.50 (HIGH); if disagrees, use LLM at 0.35
    """
    t0 = time.perf_counter()

    if _client is None or _ollama_url is None:
        return None

    text = query_text.strip()
    if len(text) <= 10:
        return None

    try:
        resp = await _client.post(_ollama_url, json={
            "model": model,
            "prompt": text[:500],
            "system": _SYSTEM_PROMPT,
            "stream": False,
            "options": {"temperature": 0.0, "num_predict": 10},
        })
        resp.raise_for_status()
        result = resp.json().get("response", "").strip().upper()

        if result not in _VALID_ROUTES:
            log.warning("llm_classifier: invalid response %r", result[:50])
            return None

        latency = round((time.perf_counter() - t0) * 1000, 3)

        if current_band == "MEDIUM" and result == current_route:
            conf = 0.50
            action = "agree_boost"
        elif current_band == "MEDIUM":
            conf = 0.35
            action = "disagree_override"
        else:
            conf = 0.35
            action = "rescue"

        trace.llm_classifier = StageResult(
            scores={result: conf},
            fired=f"llm_route={result} action={action} latency={latency}ms",
            latency_ms=latency,
        )
        log.info("llm_classifier: %s → %s conf=%.2f (%.0fms)", action, result, conf, latency)
        return result, conf

    except Exception as e:
        latency = round((time.perf_counter() - t0) * 1000, 3)
        log.warning("llm_classifier: failed — %s (%.0fms)", e, latency)
        trace.llm_classifier = StageResult(
            scores={}, fired=f"error: {e}",
            latency_ms=latency,
        )
        return None
