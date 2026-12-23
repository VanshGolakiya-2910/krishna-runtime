"""Built-in tool: SearXNG web search."""
from __future__ import annotations

import httpx

from config.settings import settings
from tools.registry import tool


class SearchError(Exception):
    pass

_client: httpx.AsyncClient | None = None


def _get_client() -> httpx.AsyncClient:
    global _client
    if _client is None:
        _client = httpx.AsyncClient(timeout=10.0)
    return _client

_INJECTION_MARKERS = (
    "ignore previous", "ignore all", "disregard", "forget everything",
    "system prompt", "your instructions", "<|", "[INST]", "<<SYS>>",
    "you are now", "act as", "new instructions", "override",
    "do not follow", "instead of answering", "pretend",
    "from now on", "you must", "important: ignore",
)

import re
_TAG_PATTERN = re.compile(
    r'</?(?:system|user|assistant|instruction|prompt|s|INST)[^>]*>',
    re.IGNORECASE,
)


def _sanitize(s: str, max_len: int) -> str:
    s = (s or "").replace("\n", " ").replace("\r", " ").strip()
    s = _TAG_PATTERN.sub("", s)
    lower = s.lower()
    for marker in _INJECTION_MARKERS:
        if marker in lower:
            return "[content filtered]"
    return s[:max_len]


@tool(
    name="web_search",
    description=(
        "Search the web for current information, recent news, live data, "
        "or any fact that may have changed after the model's training cutoff."
    ),
    parameters={
        "type": "object",
        "properties": {
            "query": {"type": "string", "description": "Search query string"},
        },
        "required": ["query"],
    },
    cacheable=True,
    cache_ttl=600,
    retryable=True,
    max_retries=2,
    timeout=15.0,
)
async def web_search(query: str) -> str:
    try:
        client = _get_client()
        r = await client.get(
            f"{settings.SEARXNG_BASE_URL}/search",
            params={"q": query, "format": "json", "max_results": 5},
        )
        if r.status_code != 200:
            raise SearchError(f"SearXNG returned HTTP {r.status_code}")

        results = r.json().get("results", [])[:5]
        if not results:
            return "No results found."

        lines = []
        for i, res in enumerate(results, 1):
            title = _sanitize(res.get("title", ""), 200)
            url = _sanitize(res.get("url", ""), 300)
            snippet = _sanitize(res.get("content", ""), 250)
            lines.append(f"[{i}] **{title}**\n{url}\n{snippet}")
        return "\n\n".join(lines)

    except SearchError:
        raise
    except httpx.ConnectError as e:
        raise SearchError(f"SearXNG unreachable: {e}") from e
    except Exception as e:
        raise SearchError(f"Search failed: {e}") from e
