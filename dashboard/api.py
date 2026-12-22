"""Dashboard endpoints.

    GET  /api/krishna/dashboard          the page (static HTML, no data)
    GET  /api/krishna/dashboard/traces   recent traces: disk log (TRACE_LOG_PATH) or ring buffer
    GET  /api/krishna/dashboard/status   Ollama / tool service / config at a glance
    POST /api/krishna/dashboard/label    "this should have been route X" → pending label file

Labels go to LABEL_DIR/pending-dashboard.yaml, the same format `devtools.label accept`
reads (marked reviewed — you chose the route). The runtime never imports devtools, so
the format is written here directly.
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import os
import threading
from pathlib import Path

import httpx
import yaml
from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

from config.settings import settings
from router.trace import get_buffer

log = logging.getLogger("krishna.dashboard")

router = APIRouter()
_PAGE = Path(__file__).with_name("index.html")
_TAIL_BYTES = 4_000_000
_label_lock = threading.Lock()

ROUTES = ("GENERAL", "CODING", "MATH", "CREATIVE", "REASONING", "SEARCH", "WEATHER")


def _enabled() -> None:
    if not settings.DASHBOARD_ENABLED:
        raise HTTPException(status_code=404, detail="dashboard disabled (DASHBOARD_ENABLED=false)")


@router.get("/api/krishna/dashboard", response_class=HTMLResponse)
async def page():
    _enabled()
    return HTMLResponse(_PAGE.read_text(encoding="utf-8"), headers={"Cache-Control": "no-store"})


def read_log(path: str, limit: int) -> list[dict]:
    """Last `limit` traces from the NDJSON log, newest first, last record per id wins."""
    p = Path(path)
    if not p.exists():
        return []
    size = p.stat().st_size
    with p.open("rb") as fh:
        if size > _TAIL_BYTES:
            fh.seek(size - _TAIL_BYTES)
            fh.readline()                         # drop the partial first line
        lines = fh.read().decode("utf-8", errors="replace").splitlines()
    by_id: dict[str, dict] = {}
    for line in lines:
        try:
            d = json.loads(line)
        except ValueError:
            continue
        if d.get("id"):
            by_id.pop(d["id"], None)              # re-insert so order = last write
            by_id[d["id"]] = d
    # newest first; ties (same ms) broken by position in the log
    ordered = sorted(enumerate(by_id.values()), key=lambda p: (p[1].get("ts", 0), p[0]), reverse=True)
    return [d for _, d in ordered][:limit]


@router.get("/api/krishna/dashboard/traces")
async def traces(limit: int = 300):
    _enabled()
    limit = max(1, min(limit, 2000))
    if settings.TRACE_LOG_PATH:
        items = await asyncio.to_thread(read_log, settings.TRACE_LOG_PATH, limit)
        source = "log"
    else:
        items, source = get_buffer().recent(limit), "memory"
    # the in-memory copy can be fresher (execution attached after the last write)
    live = {d.get("id"): d for d in get_buffer().recent(200) if d.get("id")}
    items = [live.get(d.get("id"), d) for d in items]
    return {"source": source, "count": len(items), "traces": items}


async def _get_json(client: httpx.AsyncClient, url: str, **kw):
    try:
        r = await client.get(url, timeout=3.0, **kw)
        r.raise_for_status()
        return r.json(), None
    except (httpx.HTTPError, ValueError) as e:
        return None, type(e).__name__


@router.get("/api/krishna/dashboard/status")
async def status(request: Request):
    _enabled()
    ollama: httpx.AsyncClient = request.app.state.ollama
    tools_headers = {"Authorization": f"Bearer {settings.TOOL_SERVICE_TOKEN}"} if settings.TOOL_SERVICE_TOKEN else {}
    async with httpx.AsyncClient() as client:
        (ver, ver_err), (ps, _), (tool_status, tool_err) = await asyncio.gather(
            _get_json(ollama, "/api/version"),
            _get_json(ollama, "/api/ps"),
            _get_json(client, f"{settings.TOOL_SERVICE_URL.rstrip('/')}/status", headers=tools_headers)
            if settings.TOOLS_V2_ENABLED else asyncio.sleep(0, result=(None, "disabled")),
        )
    return {
        "krishna": {
            "profile": os.environ.get("KRISHNA_PROFILE") or "(none)",
            "model_selection": settings.MODEL_SELECTION,
            "learned_router": settings.LEARNED_ROUTER_ENABLED,
            "semantic_v2": settings.SEMANTIC_V2_ENABLED,
            "reranker": settings.RERANKER_ENABLED,
            "tools_v2": settings.TOOLS_V2_ENABLED,
            "tool_mode": settings.TOOL_MODE,
            "task_routes": settings.TASK_ROUTES_ENABLED,
            "trace_log": settings.TRACE_LOG_PATH or None,
        },
        "ollama": {
            "ok": ver is not None, "error": ver_err,
            "version": (ver or {}).get("version"),
            "loaded": [{"name": m.get("name"), "size_gb": round(m.get("size", 0) / 1e9, 2),
                        "vram_gb": round(m.get("size_vram", 0) / 1e9, 2), "expires_at": m.get("expires_at")}
                       for m in (ps or {}).get("models", [])],
        },
        "tool_service": {"ok": tool_status is not None, "error": tool_err, **(tool_status or {})},
    }


class LabelRequest(BaseModel):
    id: str
    route: str


def _history(h) -> list[dict]:
    """Corpus shape: [{role, content}]. Traces logged before 2026-12-22 stored plain strings."""
    return [x if isinstance(x, dict) else {"role": "user", "content": str(x)} for x in (h or [])]


def _said7(t: dict) -> str | None:
    """The router's answer in the corpus's 7-way labels (task routes: GENERAL + live = SEARCH/WEATHER)."""
    if t.get("final_route") == "GENERAL" and t.get("live"):
        return {"web": "SEARCH", "weather": "WEATHER"}.get(t["live"], "GENERAL")
    return t.get("final_route")


def _find_trace(trace_id: str) -> dict | None:
    d = get_buffer().get(trace_id)
    if d is None and settings.TRACE_LOG_PATH:
        d = next((t for t in read_log(settings.TRACE_LOG_PATH, 2000) if t.get("id") == trace_id), None)
    return d


def _write_label(entry: dict) -> Path:
    out = Path(settings.LABEL_DIR) / "pending-dashboard.yaml"
    with _label_lock:
        out.parent.mkdir(parents=True, exist_ok=True)
        existing = []
        if out.exists():
            loaded = yaml.safe_load(out.read_text(encoding="utf-8"))
            existing = loaded if isinstance(loaded, list) else []
        existing = [e for e in existing if e.get("id") != entry["id"]] + [entry]
        header = ("# Labels from the dev dashboard (reviewed: you picked the route there).\n"
                  "# Check for anything private, then: uv run python -m devtools.label accept <this file>\n")
        out.write_text(header + yaml.safe_dump(existing, sort_keys=False, allow_unicode=True, width=120),
                       encoding="utf-8")
    return out


@router.post("/api/krishna/dashboard/label")
async def label(req: LabelRequest):
    _enabled()
    route = req.route.upper()
    if route not in ROUTES:
        raise HTTPException(status_code=400, detail=f"route must be one of {', '.join(ROUTES)}")
    t = await asyncio.to_thread(_find_trace, req.id)
    if t is None:
        raise HTTPException(status_code=404, detail="trace not found")
    query = t.get("query")
    if not query:
        raise HTTPException(status_code=409, detail="trace has no full query (recorded with DASHBOARD_ENABLED off)")
    entry = {
        "id": "observed-" + hashlib.sha1(query.encode()).hexdigest()[:10],   # same scheme as devtools.label
        "query": query, "route": route, "reviewed": True,
        "predicted": _said7(t), "confidence": round(float(t.get("confidence_score") or 0), 3),
    }
    if t.get("history"):
        entry["history"] = _history(t["history"])
    out = await asyncio.to_thread(_write_label, entry)
    log.info("dashboard: labelled %s as %s (router said %s)", entry["id"], route, entry["predicted"])
    return {"ok": True, "file": str(out), "entry_id": entry["id"]}
