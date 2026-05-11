"""
Krishna Runtime — tool router (Phase 6)
Strips client tools and injects backend-defined tools per route + confidence band.
Schemas come from the ToolRegistry, not from hardcoded dicts.
"""
from __future__ import annotations

import logging

from config.settings import settings
from routes import RouteRegistry
from tools.registry import ToolRegistry

log = logging.getLogger("krishna.tool_router")


def select_tools(body: dict, route: str, band: str = "HIGH") -> dict:
    body.pop("tools",       None)
    body.pop("tool_choice", None)

    if not settings.TOOLS_ENABLED:
        return body

    defn = RouteRegistry.get(route)
    if not defn.tools:
        return body

    if band not in ("HIGH", "LOCK") and not defn.tools_medium_allowed:
        log.debug("tool_router: skipping tools route=%s band=%s", route, band)
        return body

    tool_names = [tr.name for tr in defn.tools]
    schemas = ToolRegistry.schemas_for_route(tool_names)
    if schemas:
        body["tools"] = schemas
        choice = defn.tools[0].choice if defn.tools else ""
        if choice:
            body["tool_choice"] = choice

    log.info(
        "tool_router: route=%s band=%s injected=[%s]",
        route, band,
        ", ".join(tool_names),
    )
    return body
