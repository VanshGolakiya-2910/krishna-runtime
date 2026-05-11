"""Inject X-Krishna-* headers into inference responses."""
from __future__ import annotations

from fastapi import Request
from starlette.middleware.base import BaseHTTPMiddleware

_INFERENCE_PATHS = {"/api/chat", "/api/generate"}


class ResponseMetadataMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request: Request, call_next):
        response = await call_next(request)

        if request.url.path not in _INFERENCE_PATHS:
            return response

        plan = getattr(request.state, "krishna_plan", None)
        if plan:
            response.headers["X-Krishna-Route"] = plan.route
            response.headers["X-Krishna-Band"] = plan.confidence_band
            response.headers["X-Krishna-Model"] = plan.model
            response.headers["X-Krishna-Confidence"] = f"{plan.confidence:.3f}"
            if hasattr(plan, "method"):
                response.headers["X-Krishna-Method"] = plan.method

        return response
