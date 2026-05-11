"""Streaming interstitials — "Searching the web..." before slow operations."""
from __future__ import annotations

import json
from datetime import datetime, timezone

from config.settings import settings

INTERSTITIALS = {
    "web_search": "Searching the web...\n\n",
    "get_weather": "Checking the weather...\n\n",
    "tool_call": "Running tools...\n\n",
    "thinking": "Thinking...\n\n",
    "fallback": "Retrying with a different model...\n\n",
}


def should_emit() -> bool:
    return settings.INTERSTITIAL_ENABLED


def make_chunk(model: str, text: str) -> bytes:
    return json.dumps({
        "model": model,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "message": {"role": "assistant", "content": text},
        "done": False,
    }).encode() + b"\n"
