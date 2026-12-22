"""The output contract every tool returns, and the registry tools register into.

A tool is an async function taking a pydantic args model and returning ToolResult.
The args model doubles as the JSON schema the LLM sees, so the schema and the
validation can never drift apart.
"""
from __future__ import annotations

import contextvars
import time
from dataclasses import dataclass
from typing import Awaitable, Callable

from pydantic import BaseModel, Field, ValidationError


class Source(BaseModel):
    n: int
    title: str = ""
    url: str
    date: str | None = None


class ToolResult(BaseModel):
    ok: bool
    tool: str
    content: str = Field(description="Model-ready text, already trimmed to budget")
    sources: list[Source] = []
    truncated: bool = False
    error: str | None = None
    latency_ms: float = 0.0
    data: dict | None = None            # structured extras for non-LLM callers

    @classmethod
    def fail(cls, tool: str, message: str) -> "ToolResult":
        """An error the *model* can act on — no stack traces."""
        return cls(ok=False, tool=tool, content=message, error=message)


class ToolError(Exception):
    """Raise inside a tool for an expected, model-readable failure."""


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    args: type[BaseModel]
    fn: Callable[[BaseModel], Awaitable[ToolResult]]
    timeout_s: float = 30.0

    def schema(self) -> dict:
        """OpenAI/Ollama function-tool schema."""
        params = self.args.model_json_schema()
        params.pop("title", None)
        for prop in params.get("properties", {}).values():
            prop.pop("title", None)
        return {"type": "function", "function": {"name": self.name, "description": self.description, "parameters": params}}


_REGISTRY: dict[str, ToolSpec] = {}

# Recent calls for /status (dashboard). Args are previewed, results are not stored.
from collections import deque  # noqa: E402

RECENT: deque[dict] = deque(maxlen=300)
CALLER: contextvars.ContextVar[str] = contextvars.ContextVar("tool_caller", default="-")   # who called (dashboard)


def _preview(args) -> str:
    import json as _json
    try:
        s = _json.dumps(args, ensure_ascii=False, default=str)
    except (TypeError, ValueError):
        s = str(args)
    return s if len(s) <= 160 else s[:157] + "..."


def tool(name: str, description: str, args: type[BaseModel], timeout_s: float = 30.0):
    def deco(fn):
        if name in _REGISTRY:
            raise ValueError(f"duplicate tool {name}")
        _REGISTRY[name] = ToolSpec(name, description, args, fn, timeout_s)
        return fn
    return deco


def registry() -> dict[str, ToolSpec]:
    return dict(_REGISTRY)


async def execute(name: str, raw_args: dict | str | None) -> ToolResult:
    """Validate args, run with timeout, and always return a ToolResult."""
    import asyncio
    import json
    import logging

    log = logging.getLogger("tool_service.execute")
    spec = _REGISTRY.get(name)
    if spec is None:
        return ToolResult.fail(name, f"Unknown tool '{name}'. Available: {', '.join(sorted(_REGISTRY))}")
    if isinstance(raw_args, str):                     # some models send arguments as a JSON string
        try:
            raw_args = json.loads(raw_args) if raw_args.strip() else {}
        except ValueError:
            return ToolResult.fail(name, "Arguments were not valid JSON.")
    try:
        args = spec.args.model_validate(raw_args or {})
    except ValidationError as e:
        problems = "; ".join(f"{'.'.join(map(str, err['loc'])) or 'args'}: {err['msg']}" for err in e.errors())
        return ToolResult.fail(name, f"Invalid arguments for {name}: {problems}")

    t0 = time.perf_counter()
    try:
        result = await asyncio.wait_for(spec.fn(args), timeout=spec.timeout_s)
    except ToolError as e:
        result = ToolResult.fail(name, str(e))
    except asyncio.TimeoutError:
        result = ToolResult.fail(name, f"{name} timed out after {spec.timeout_s:.0f}s.")
    except Exception:  # noqa: BLE001 — never leak internals to the model
        log.exception("tool %s crashed", name)
        result = ToolResult.fail(name, f"{name} failed unexpectedly.")
    result.latency_ms = round((time.perf_counter() - t0) * 1000, 1)
    RECENT.appendleft({"ts": round(time.time(), 3), "tool": name, "ok": result.ok, "latency_ms": result.latency_ms,
                       "caller": CALLER.get(), "args": _preview(raw_args),
                       "error": None if result.ok else result.content[:200], "chars": len(result.content)})
    return result
