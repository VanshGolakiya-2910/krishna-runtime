"""
Krishna Runtime — route registry (Phase 2)
Single source of truth for all route configuration.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field


@dataclass(frozen=True)
class IntentPattern:
    weight: float
    pattern: re.Pattern


@dataclass(frozen=True)
class LockPattern:
    name: str
    pattern: re.Pattern


@dataclass(frozen=True)
class ToolRef:
    name: str
    choice: str = "auto"


@dataclass(frozen=True)
class RouteDefinition:
    name: str

    # Router stages
    intent_patterns: tuple[IntentPattern, ...] = ()
    domain_terms: tuple[str, ...] = ()
    context_keywords: frozenset[str] = frozenset()
    prototype_phrases: tuple[str, ...] = ()
    suppresses: dict[str, float] = field(default_factory=dict)
    lock_patterns: tuple[LockPattern, ...] = ()
    structure_signals: dict[str, float] = field(default_factory=dict)

    # Planner
    model: str = ""
    model_high: str | None = None
    temperature: float = 0.7
    system_prompt: str | None = None
    memory_mode: str = "standard"
    think: bool | None = None

    # Reliability (Phase 5)
    timeout_seconds: float = 30.0
    fallback_model: str | None = None

    # Tools
    tools: tuple[ToolRef, ...] = ()
    tools_medium_allowed: bool = False

    # Guard
    hallucination_guard: bool = False


# ── Tool refs (shared across routes) ─────────────────────────────────────────

WEB_SEARCH_TOOL = ToolRef(name="web_search", choice="auto")
GET_WEATHER_TOOL = ToolRef(name="get_weather", choice="auto")


# ── Registry ─────────────────────────────────────────────────────────────────

class RouteRegistry:
    _routes: dict[str, RouteDefinition] = {}

    @classmethod
    def register(cls, defn: RouteDefinition) -> None:
        cls._routes[defn.name] = defn

    @classmethod
    def get(cls, name: str) -> RouteDefinition:
        try:
            return cls._routes[name]
        except KeyError:
            raise KeyError(
                f"Route '{name}' not found in registry. "
                f"Registered routes: {list(cls._routes.keys())}"
            )

    @classmethod
    def all(cls) -> dict[str, RouteDefinition]:
        return dict(cls._routes)

    @classmethod
    def names(cls) -> tuple[str, ...]:
        return tuple(cls._routes.keys())
