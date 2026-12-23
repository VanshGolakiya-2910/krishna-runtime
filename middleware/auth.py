"""Static-token authentication middleware — two-tier: user + admin."""
from __future__ import annotations

import logging
import secrets

from fastapi import Request
from fastapi.responses import JSONResponse
from starlette.middleware.base import BaseHTTPMiddleware

from config.settings import settings

log = logging.getLogger("krishna.auth")

_PUBLIC_PATHS = {
    "/api/krishna/health",
    "/api/tags",
    "/api/version",
}

_ADMIN_PATHS = {
    "/api/krishna/debug",
    "/api/krishna/stats",
    "/api/krishna/tools",
    "/api/krishna/config",
    "/api/krishna/models",
    "/api/krishna/dashboard/traces",
    "/api/krishna/dashboard/status",
    "/api/krishna/dashboard/label",
    "/api/krishna/dashboard/architecture.json",
}


class AuthMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request: Request, call_next):
        if not settings.AUTH_ENABLED:
            return await call_next(request)

        path = request.url.path

        if path in _PUBLIC_PATHS:
            return await call_next(request)

        token = _extract_token(request)

        if path in _ADMIN_PATHS:
            if not settings.ADMIN_TOKEN:
                return await call_next(request)
            if not token or not secrets.compare_digest(token, settings.ADMIN_TOKEN):
                log.warning("auth: admin access denied for %s from %s", path, request.client.host if request.client else "unknown")
                return JSONResponse(
                    status_code=403,
                    content={"error": "Admin access denied", "detail": "Invalid or missing admin token"},
                )
            return await call_next(request)

        if not settings.AUTH_TOKEN:
            return await call_next(request)

        if not token or not secrets.compare_digest(token, settings.AUTH_TOKEN):
            log.warning("auth: access denied from %s", request.client.host if request.client else "unknown")
            return JSONResponse(
                status_code=401,
                content={"error": "Unauthorized", "detail": "Invalid or missing API token"},
            )

        return await call_next(request)


def _extract_token(request: Request) -> str | None:
    auth = request.headers.get("authorization", "")
    if auth.startswith("Bearer "):
        return auth[7:].strip()
    return None
