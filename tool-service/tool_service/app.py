"""HTTP API.

    GET  /health            liveness + registered tools
    GET  /tools             function schemas (OpenAI/Ollama format) for native tool calling
    POST /execute           {"name": ..., "arguments": {...}} → ToolResult

Run: uv run uvicorn tool_service.app:app --port 11436
"""
from __future__ import annotations

import hmac
import logging

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from tool_service import tools  # noqa: F401 — registers tools
from tool_service.config import settings
from tool_service.contract import ToolResult, execute, registry

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("tool_service")

app = FastAPI(title="Krishna Tool Service", version="0.1.0")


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
    result = await execute(req.name, req.arguments)
    log.info("execute %s ok=%s %.0fms caller=%s", req.name, result.ok, result.latency_ms, req.caller or "-")
    return result
