"""
Krishna Runtime — execution planner (Stage 8)
Maps route + confidence band → full ExecutionPlan.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from routes import RouteRegistry


@dataclass
class ExecutionPlan:
    route:           str
    confidence:      float
    confidence_band: str
    model:           str
    temperature:     float
    system_prompt:   str | None
    memory_mode:     str
    method:          str
    think:           bool | None = None
    scores:          dict = field(default_factory=dict)
    _trace_dict:     dict | None = field(default=None, repr=False)


def build_plan(
    route:        str,
    confidence:   float,
    band:         str,
    method:       str,
    model:        str,
    scores:       dict | None = None,
) -> ExecutionPlan:
    defn = RouteRegistry.get(route)
    return ExecutionPlan(
        route           = route,
        confidence      = confidence,
        confidence_band = band,
        model           = model,
        temperature     = defn.temperature,
        system_prompt   = defn.system_prompt,
        memory_mode     = defn.memory_mode,
        method          = method,
        think           = defn.think,
        scores          = scores or {},
    )


def build_override_plan(model: str, method: str) -> ExecutionPlan:
    return ExecutionPlan(
        route           = "OVERRIDE",
        confidence      = 1.0,
        confidence_band = "LOCK",
        model           = model,
        temperature     = 0.7,
        system_prompt   = None,
        memory_mode     = "standard",
        method          = method,
        think           = None,
        scores          = {},
    )
