"""Live view of Ollama's models: installed (+capabilities), and which are loaded right now.

Cached so selection costs ~nothing per request:
  /api/tags  (installed)  — refreshed every TAGS_TTL seconds
  /api/show  (capabilities, context) — once per model digest
  /api/ps    (loaded)     — refreshed every PS_TTL seconds
Failures keep the last good snapshot; with no snapshot at all, callers fall back to pinned
models.
"""
from __future__ import annotations

import asyncio
import logging
import time

import httpx

from pipeline.model_select import CatalogSnapshot, ModelInfo

log = logging.getLogger("krishna.model_catalog")

TAGS_TTL = 60.0
PS_TTL = 3.0


def _norm(name: str) -> str:
    return name if ":" in name else f"{name}:latest"


class ModelCatalog:
    def __init__(self) -> None:
        self._installed: dict[str, ModelInfo] = {}
        self._show_cache: dict[str, tuple[frozenset[str], int | None]] = {}   # digest → caps, ctx
        self._loaded: frozenset[str] = frozenset()
        self._tags_at = 0.0
        self._ps_at = 0.0
        self._lock = asyncio.Lock()

    def snapshot(self) -> CatalogSnapshot | None:
        if not self._installed:
            return None
        return CatalogSnapshot(installed=dict(self._installed), loaded=self._loaded)

    def info(self, model: str) -> ModelInfo | None:
        return self._installed.get(_norm(model))

    async def refresh(self, client: httpx.AsyncClient, *, force: bool = False) -> CatalogSnapshot | None:
        now = time.monotonic()
        if not force and now - self._tags_at < TAGS_TTL and now - self._ps_at < PS_TTL:
            return self.snapshot()
        async with self._lock:
            now = time.monotonic()
            if force or now - self._tags_at >= TAGS_TTL:
                await self._refresh_tags(client)
                self._tags_at = time.monotonic()
            if force or now - self._ps_at >= PS_TTL:
                await self._refresh_ps(client)
                self._ps_at = time.monotonic()
        return self.snapshot()

    async def _refresh_tags(self, client: httpx.AsyncClient) -> None:
        try:
            rsp = await client.get("/api/tags", timeout=3.0)
            rsp.raise_for_status()
            models = rsp.json().get("models", [])
        except (httpx.HTTPError, ValueError) as e:
            log.warning("model_catalog: /api/tags failed — keeping last snapshot (%s)", e)
            return
        installed: dict[str, ModelInfo] = {}
        for m in models:
            name, digest = _norm(m["name"]), m.get("digest", m["name"])
            if digest not in self._show_cache:
                self._show_cache[digest] = await self._show(client, name)
            caps, ctx_len = self._show_cache[digest]
            installed[name] = ModelInfo(name, round(m.get("size", 0) / 1024**3, 2), caps, ctx_len)
        self._installed = installed

    async def _show(self, client: httpx.AsyncClient, name: str) -> tuple[frozenset[str], int | None]:
        try:
            rsp = await client.post("/api/show", json={"model": name}, timeout=5.0)
            rsp.raise_for_status()
            d = rsp.json()
        except (httpx.HTTPError, ValueError) as e:
            log.warning("model_catalog: /api/show %s failed (%s)", name, e)
            return frozenset(), None
        ctx = next((v for k, v in (d.get("model_info") or {}).items() if k.endswith(".context_length")), None)
        return frozenset(d.get("capabilities") or ()), ctx

    async def _refresh_ps(self, client: httpx.AsyncClient) -> None:
        try:
            rsp = await client.get("/api/ps", timeout=2.0)
            rsp.raise_for_status()
            self._loaded = frozenset(_norm(m["name"]) for m in rsp.json().get("models", []))
        except (httpx.HTTPError, ValueError) as e:
            log.debug("model_catalog: /api/ps failed (%s)", e)


_catalog = ModelCatalog()


def get_catalog() -> ModelCatalog:
    return _catalog


def reset_catalog() -> ModelCatalog:
    global _catalog
    _catalog = ModelCatalog()
    return _catalog
