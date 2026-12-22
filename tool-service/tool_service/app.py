"""HTTP API.

    GET  /health            liveness + registered tools
    GET  /tools             function schemas (OpenAI/Ollama format) for native tool calling
    POST /execute           {"name": ..., "arguments": {...}} → ToolResult
    POST /resolve           mode A: pre-run tools for models that can't call them (resolve.py)
    /mcp                    the same tools over MCP (Streamable HTTP) — see mcp_server.py

Run: uv run uvicorn tool_service.app:app --port 11436
"""
from __future__ import annotations

import contextlib
import hmac
import logging

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from starlette.routing import Route

from tool_service import tools  # noqa: F401 — registers tools
from tool_service.config import settings
from tool_service.contract import CALLER, RECENT, ToolResult, execute, registry
from tool_service.status import status_report
from tool_service.mcp_server import MCPEndpoint, build_session_manager
from tool_service.resolve import ResolveRequest, ResolveResponse, resolve

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("tool_service")

mcp_manager = build_session_manager()


@contextlib.asynccontextmanager
async def lifespan(_app):
    async with mcp_manager.run():
        yield


app = FastAPI(title="Krishna Tool Service", version="0.1.0", lifespan=lifespan)
app.router.routes.append(Route("/mcp", endpoint=MCPEndpoint(mcp_manager), methods=["GET", "POST", "DELETE"]))


@app.middleware("http")
async def auth(request: Request, call_next):
    if settings.AUTH_TOKEN and request.url.path != "/health":
        got = request.headers.get("authorization", "").removeprefix("Bearer ").strip()
        if not hmac.compare_digest(got, settings.AUTH_TOKEN):
            return JSONResponse({"error": "unauthorized"}, status_code=401)
    return await call_next(request)


@app.get("/health")
async def health():
    return {"status": "ok", "tools": sorted(registry())}


@app.get("/tools")
async def list_tools(names: str | None = None):
    specs = registry()
    wanted = set(names.split(",")) if names else set(specs)
    return {"tools": [s.schema() for n, s in sorted(specs.items()) if n in wanted]}


class ExecuteRequest(BaseModel):
    name: str
    arguments: dict | str | None = None
    caller: str | None = None


@app.post("/execute", response_model=ToolResult)
async def execute_tool(req: ExecuteRequest) -> ToolResult:
    CALLER.set(req.caller or "http")
    result = await execute(req.name, req.arguments)
    log.info("execute %s ok=%s %.0fms caller=%s", req.name, result.ok, result.latency_ms, req.caller or "-")
    return result


@app.post("/resolve", response_model=ResolveResponse)
async def resolve_tools(req: ResolveRequest) -> ResolveResponse:
    CALLER.set(f"{req.caller or 'http'}/resolve")
    out = await resolve(req)
    log.info("resolve ran=%s skipped=%d %.0fms caller=%s", [r.tool for r in out.ran], len(out.skipped),
             out.latency_ms, req.caller or "-")
    return out


@app.get("/status")
async def status():
    """Dashboard view: dependencies + recent calls + per-tool stats."""
    return await status_report(list(RECENT))
