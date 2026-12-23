"""Consistent error envelope — no Python tracebacks reach the client."""
from __future__ import annotations

import logging

import httpx
from fastapi import Request
from fastapi.responses import JSONResponse
from starlette.middleware.base import BaseHTTPMiddleware

log = logging.getLogger("krishna.errors")

_SAFE_TYPES = (
    ValueError, TypeError, KeyError,
    httpx.ConnectError, httpx.ConnectTimeout,
    httpx.ReadTimeout, httpx.RemoteProtocolError,
)


class ErrorEnvelopeMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request: Request, call_next):
        try:
            return await call_next(request)
        except Exception as e:
            rid = getattr(request.state, "request_id", None)
            log.error("unhandled error on %s %s (rid=%s): %s", request.method, request.url.path, rid, e, exc_info=True)
            body = {
                "error": "Internal server error",
                "type": type(e).__name__,
                "detail": str(e) if isinstance(e, _SAFE_TYPES) else "An internal error occurred",
                "path": request.url.path,
            }
            if rid:
                body["request_id"] = rid
            return JSONResponse(status_code=500, content=body)
