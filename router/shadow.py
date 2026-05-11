"""
Krishna Runtime — shadow router (Phase 3)
When SHADOW_ROUTER_ENABLED=true, every live request runs classify() a second
time as a fire-and-forget asyncio task. Only disagreements are logged to
logs/shadow-routes.ndjson. Never affects the production response.
"""
from __future__ import annotations

import asyncio
import contextvars
import hashlib
import json
import logging
import time
from pathlib import Path

log = logging.getLogger("krishna.router.shadow")

_log_path: Path | None = None
_ready = False
_in_shadow: contextvars.ContextVar[bool] = contextvars.ContextVar("_in_shadow", default=False)


def init(log_dir: str = "logs") -> None:
    global _log_path, _ready
    _log_path = Path(log_dir) / "shadow-routes.ndjson"
    _log_path.parent.mkdir(parents=True, exist_ok=True)
    _ready = True
    log.info("shadow router initialized — logging to %s", _log_path)


def submit(body: dict, prod_route: str, prod_band: str, prod_confidence: float) -> None:
    if not _ready or _in_shadow.get():
        return
    try:
        loop = asyncio.get_running_loop()
        loop.create_task(_run(body, prod_route, prod_band, prod_confidence))
    except RuntimeError:
        pass


async def _run(body: dict, prod_route: str, prod_band: str, prod_confidence: float) -> None:
    _in_shadow.set(True)
    try:
        from router.router import classify

        plan = await classify(body)
        if plan.route != prod_route:
            last_msg = (body.get("messages") or [{}])[-1].get("content", "")
            query_hash = hashlib.sha256(
                json.dumps(last_msg).encode()
            ).hexdigest()[:16]
            entry = {
                "ts": time.time(),
                "query_hash": query_hash,
                "prod": {
                    "route": prod_route,
                    "band": prod_band,
                    "confidence": prod_confidence,
                },
                "shadow": {
                    "route": plan.route,
                    "band": plan.confidence_band,
                    "confidence": plan.confidence,
                },
            }
            with _log_path.open("a") as f:
                f.write(json.dumps(entry) + "\n")
    except Exception as e:
        log.warning("shadow router error: %s", e)
