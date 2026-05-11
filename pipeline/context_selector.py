"""
Krishna Runtime — Stage 5: Context Selector

Trims the messages array before it reaches Ollama so that each request
carries only as much history as the route actually needs.

memory_mode is set per-route in ExecutionPlan:
  off      → SEARCH/WEATHER: stateless lookup, only current user message
  standard → GENERAL/CODING/MATH: last CONTEXT_WINDOW_STANDARD messages
  extended → CREATIVE/REASONING: last CONTEXT_WINDOW_EXTENDED messages
"""
from __future__ import annotations

from config.settings import settings


def _msg_chars(m: dict) -> int:
    content = m.get("content", "")
    if isinstance(content, str):
        return len(content)
    if isinstance(content, list):
        return sum(len(p.get("text", "")) for p in content if isinstance(p, dict))
    return 0


def trim(body: dict, memory_mode: str) -> dict:
    """Trim body["messages"] to the window allowed by memory_mode."""
    messages = body.get("messages")
    if not messages:
        return body

    # System message (index 0) always survives — it carries Open WebUI context
    # and will later receive the route-specific system prompt at Stage 7.
    if messages[0].get("role") == "system":
        system, rest = messages[:1], messages[1:]
    else:
        system, rest = [], messages

    if memory_mode == "off":
        last_user = next((m for m in reversed(rest) if m.get("role") == "user"), None)
        rest = [last_user] if last_user else []

    elif memory_mode == "standard":
        rest = rest[-settings.CONTEXT_WINDOW_STANDARD:]

    elif memory_mode == "extended":
        rest = rest[-settings.CONTEXT_WINDOW_EXTENDED:]

    # Unknown memory_mode → pass through unchanged

    char_budgets = {
        "off": settings.CONTEXT_CHARS_OFF,
        "standard": settings.CONTEXT_CHARS_STANDARD,
        "extended": settings.CONTEXT_CHARS_EXTENDED,
    }
    budget = char_budgets.get(memory_mode)
    if budget and len(rest) > 1:
        total = sum(_msg_chars(m) for m in rest)
        while total > budget and len(rest) > 1:
            total -= _msg_chars(rest.pop(0))

    body["messages"] = system + rest
    return body
