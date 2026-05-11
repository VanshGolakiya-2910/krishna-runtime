"""Tool registry — decorator-based tool registration with schema generation."""
from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Callable

log = logging.getLogger("krishna.tools.registry")


@dataclass(frozen=True)
class ToolDefinition:
    name: str
    description: str
    parameters: dict
    handler: Callable
    cacheable: bool = False
    cache_ttl: int = 300
    retryable: bool = True
    max_retries: int = 1
    timeout: float = 10.0

    def to_ollama_schema(self) -> dict:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }


class ToolRegistry:
    _tools: dict[str, ToolDefinition] = {}

    @classmethod
    def register(cls, defn: ToolDefinition) -> None:
        if defn.name in cls._tools:
            log.warning("tools: overwriting existing tool %s", defn.name)
        cls._tools[defn.name] = defn
        log.info("tools: registered %s", defn.name)

    @classmethod
    def get(cls, name: str) -> ToolDefinition | None:
        return cls._tools.get(name)

    @classmethod
    def all(cls) -> dict[str, ToolDefinition]:
        return dict(cls._tools)

    @classmethod
    def schemas_for_route(cls, tool_names: list[str]) -> list[dict]:
        return [
            cls._tools[n].to_ollama_schema()
            for n in tool_names
            if n in cls._tools
        ]

    @classmethod
    def clear(cls) -> None:
        cls._tools.clear()


def tool(
    name: str,
    description: str,
    parameters: dict,
    cacheable: bool = False,
    cache_ttl: int = 300,
    retryable: bool = True,
    max_retries: int = 1,
    timeout: float = 10.0,
):
    def decorator(fn: Callable) -> Callable:
        defn = ToolDefinition(
            name=name,
            description=description,
            parameters=parameters,
            handler=fn,
            cacheable=cacheable,
            cache_ttl=cache_ttl,
            retryable=retryable,
            max_retries=max_retries,
            timeout=timeout,
        )
        ToolRegistry.register(defn)
        return fn
    return decorator
