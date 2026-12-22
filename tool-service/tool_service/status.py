"""/status — what the dashboard shows about the tool service."""
from __future__ import annotations

import asyncio
import shutil
import time

import httpx

from tool_service.config import settings
from tool_service.contract import registry

_cache: dict[str, tuple[float, object]] = {}
TTL = 30.0


async def _cached(key: str, fn):
    hit = _cache.get(key)
    if hit and time.monotonic() - hit[0] < TTL:
        return hit[1]
    val = await fn()
    _cache[key] = (time.monotonic(), val)
    return val


async def _sandbox() -> dict:
    if shutil.which("docker") is None:
        return {"ok": False, "detail": "docker not installed"}
    p = await asyncio.create_subprocess_exec("docker", "image", "inspect", settings.SANDBOX_IMAGE,
                                             stdout=asyncio.subprocess.DEVNULL, stderr=asyncio.subprocess.DEVNULL)
    ok = await p.wait() == 0
    return {"ok": ok, "detail": settings.SANDBOX_IMAGE if ok else f"image {settings.SANDBOX_IMAGE} not built"}


async def _searxng() -> dict:
    try:
        async with httpx.AsyncClient(timeout=3.0) as c:
            r = await c.get(f"{settings.SEARXNG_BASE_URL}/search", params={"q": "ping", "format": "json"})
        return {"ok": r.status_code == 200, "detail": f"HTTP {r.status_code}"}
    except httpx.HTTPError as e:
        return {"ok": False, "detail": type(e).__name__}


def _pct(vals: list[float], q: float) -> float | None:
    if not vals:
        return None
    vals = sorted(vals)
    return round(vals[min(len(vals) - 1, int(q * len(vals)))], 1)


async def status_report(recent: list[dict]) -> dict:
    sandbox, searxng = await asyncio.gather(_cached("sandbox", _sandbox), _cached("searxng", _searxng))
    per_tool = {}
    for name in sorted(registry()):
        calls = [c for c in recent if c["tool"] == name]
        lat = [c["latency_ms"] for c in calls]
        per_tool[name] = {"calls": len(calls), "ok": sum(c["ok"] for c in calls),
                          "p50_ms": _pct(lat, 0.5), "p95_ms": _pct(lat, 0.95)}
    return {"status": "ok", "tools": sorted(registry()), "dependencies": {"sandbox": sandbox, "searxng": searxng},
            "per_tool": per_tool, "recent": recent[:100]}
