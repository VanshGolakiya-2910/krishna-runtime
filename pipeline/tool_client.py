"""HTTP client for the tool service (tool-service/). The only coupling is this contract:

    GET  {TOOL_SERVICE_URL}/tools    → {"tools": [<ollama function schema>, ...]}
    POST {TOOL_SERVICE_URL}/execute  {"name", "arguments", "caller"} → ToolResult JSON

Krishna never imports tool code; the service never imports Krishna.
"""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from pathlib import Path

import httpx
import yaml

from config.settings import settings

log = logging.getLogger("krishna.tool_client")

SCHEMA_TTL_S = 60.0


@dataclass(frozen=True)
class RoutePolicy:
    tools: tuple[str, ...]
    required: bool = False
    fallback_tool: str | None = None
    fallback_arg: str | None = None
    hint: str = ""
    url_only: tuple[str, ...] = ()       # offered only when the user's message contains a URL


@dataclass(frozen=True)
class Limits:
    max_rounds: int = 4
    max_tool_seconds: float = 60.0
    max_result_chars: int = 6000


@dataclass(frozen=True)
class ToolPolicy:
    routes: dict[str, RoutePolicy]
    limits: Limits
    weak_tool_callers: frozenset[str] = frozenset()
    live: tuple[tuple[str, str], ...] = ()     # live need → route whose policy it adds (TASK_ROUTES_ENABLED)

    @classmethod
    def load(cls, path: str | Path) -> "ToolPolicy":
        raw = yaml.safe_load(Path(path).read_text()) or {}
        routes = {}
        for route, spec in (raw.get("routes") or {}).items():
            fb = spec.get("fallback") or {}
            routes[route.upper()] = RoutePolicy(
                tools=tuple(spec.get("tools") or ()),
                required=bool(spec.get("required", False)),
                fallback_tool=fb.get("tool"), fallback_arg=fb.get("arg"),
                hint=(spec.get("hint") or "").strip(),
                url_only=tuple(spec.get("url_only") or ("fetch_url",)),
            )
        lim = raw.get("limits") or {}
        return cls(routes, Limits(int(lim.get("max_rounds", 4)), float(lim.get("max_tool_seconds", 60)),
                                  int(lim.get("max_result_chars", 6000))),
                   frozenset(raw.get("weak_tool_callers") or ()),
                   tuple((k, str(v).upper()) for k, v in (raw.get("live") or {}).items()))

    def for_route(self, route: str) -> RoutePolicy | None:
        p = self.routes.get(route)
        return p if p and p.tools else None

    def for_request(self, route: str, live: str | None = None) -> RoutePolicy | None:
        """The task route's policy plus the live need's (TASK_ROUTES_ENABLED): MATH + web →
        calculator and web_search, with web_search required as on the SEARCH route."""
        extra = self.for_route(dict(self.live).get(live, "")) if live else None
        base = self.for_route(route)
        if extra is None:
            return base
        if base is None:
            return extra
        own = [t for t in base.tools if t not in base.url_only]      # GENERAL's fetch hint only fits with a link
        return RoutePolicy(
            tools=tuple(dict.fromkeys(base.tools + extra.tools)),
            required=extra.required, fallback_tool=extra.fallback_tool, fallback_arg=extra.fallback_arg,
            hint=" ".join(h for h in (extra.hint, base.hint if own else "") if h),
            url_only=tuple(dict.fromkeys(base.url_only + extra.url_only)),
        )


_policy_cache: tuple[str, float, ToolPolicy] | None = None


def get_policy() -> ToolPolicy:
    global _policy_cache
    path = Path(settings.TOOL_POLICY_PATH)
    mtime = path.stat().st_mtime
    if _policy_cache is None or _policy_cache[0] != str(path) or _policy_cache[1] != mtime:
        _policy_cache = (str(path), mtime, ToolPolicy.load(path))
    return _policy_cache[2]


class ToolServiceError(Exception):
    pass


class ToolClient:
    def __init__(self, base_url: str, token: str = "", client: httpx.AsyncClient | None = None):
        self.base_url = base_url.rstrip("/")
        self._headers = {"Authorization": f"Bearer {token}"} if token else {}
        self._client = client
        self._schemas: dict[str, dict] = {}
        self._fetched_at = 0.0

    def _http(self) -> httpx.AsyncClient:
        if self._client is None:
            self._client = httpx.AsyncClient(timeout=httpx.Timeout(90.0, connect=2.0))
        return self._client

    async def schemas(self, names: tuple[str, ...]) -> list[dict]:
        if not self._schemas or time.monotonic() - self._fetched_at > SCHEMA_TTL_S:
            try:
                r = await self._http().get(f"{self.base_url}/tools", headers=self._headers, timeout=3.0)
                r.raise_for_status()
                self._schemas = {t["function"]["name"]: t for t in r.json()["tools"]}
                self._fetched_at = time.monotonic()
            except (httpx.HTTPError, KeyError, ValueError) as e:
                if not self._schemas:
                    raise ToolServiceError(f"tool service unavailable: {type(e).__name__}") from e
                log.warning("tool_client: schema refresh failed (%s) — using cached", type(e).__name__)
        return [self._schemas[n] for n in names if n in self._schemas]

    async def resolve(self, messages: list[dict], tools: list[str], required: list[str],
                      timeout: float) -> dict | None:
        """Mode A. None if the service is unreachable — the caller answers without tools."""
        try:
            r = await self._http().post(f"{self.base_url}/resolve", headers=self._headers, timeout=timeout,
                                        json={"messages": messages[-12:], "tools": tools,
                                              "required": required, "caller": "krishna"})
            r.raise_for_status()
            return r.json()
        except (httpx.HTTPError, ValueError) as e:
            log.warning("tool_client: resolve failed: %s", e)
            return None

    async def execute(self, name: str, arguments, timeout: float) -> dict:
        try:
            r = await self._http().post(f"{self.base_url}/execute", headers=self._headers, timeout=timeout,
                                        json={"name": name, "arguments": arguments, "caller": "krishna"})
            r.raise_for_status()
            return r.json()
        except httpx.TimeoutException:
            return {"ok": False, "tool": name, "content": f"{name} took too long and was stopped.", "sources": []}
        except (httpx.HTTPError, ValueError) as e:
            log.warning("tool_client: execute %s failed: %s", name, e)
            return {"ok": False, "tool": name, "content": f"{name} is unavailable right now.", "sources": []}


_client: ToolClient | None = None
_injected = False


def get_client() -> ToolClient:
    global _client
    if _injected:
        return _client
    if _client is None or _client.base_url != settings.TOOL_SERVICE_URL.rstrip("/"):
        _client = ToolClient(settings.TOOL_SERVICE_URL, settings.TOOL_SERVICE_TOKEN)
    return _client


def reset_client(client=None) -> None:
    """Tests: inject a fake client (or None to go back to settings)."""
    global _client, _injected
    _client, _injected = client, client is not None
