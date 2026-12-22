"""Capability-based model selection (MODEL_SELECTION=registry).

Pure scoring logic: given the registry (config/models.yaml) and a catalog snapshot of what
Ollama has installed/loaded, rank candidate models for a task. No I/O here — the live
catalog lives in pipeline/model_catalog.py, the stage wiring in pipeline/stages.py.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import yaml


@dataclass(frozen=True)
class ModelInfo:
    """What Ollama reports about one installed model."""
    name: str
    size_gb: float
    capabilities: frozenset[str] = frozenset()
    context_length: int | None = None

    @property
    def thinking(self) -> bool:
        return "thinking" in self.capabilities

    @property
    def tools(self) -> bool:
        return "tools" in self.capabilities

    @property
    def generates(self) -> bool:
        # embedding-only models report ["embedding"]; never route chat to them
        return "completion" in self.capabilities or not self.capabilities


@dataclass(frozen=True)
class CatalogSnapshot:
    installed: dict[str, ModelInfo]
    loaded: frozenset[str] = frozenset()


@dataclass
class Registry:
    default_strength: float
    tasks: dict[str, dict]
    strengths: dict[str, dict[str, float]]

    @classmethod
    def load(cls, path: str | Path) -> "Registry":
        data = yaml.safe_load(Path(path).read_text()) or {}
        return cls(
            default_strength=float(data.get("default_strength", 0.3)),
            tasks={k: (v or {}) for k, v in (data.get("tasks") or {}).items()},
            strengths={name: (m or {}).get("strengths", {}) for name, m in (data.get("models") or {}).items()},
        )

    def strength(self, model: str, task: str) -> float:
        s = self.strengths.get(model)
        if s is None:
            s = self.strengths.get(_base_tag(model), {})
        return float(s.get(task, self.default_strength))


def _base_tag(name: str) -> str:
    return name.removesuffix(":latest")


@dataclass
class Candidate:
    model: str
    score: float
    strength: float
    loaded: bool
    size_gb: float
    why: str = ""


@dataclass
class Selection:
    model: str | None
    ranked: list[Candidate] = field(default_factory=list)
    reason: str = ""

    def chain(self, limit: int = 3) -> list[str]:
        return [c.model for c in self.ranked[:limit]]

    def to_dict(self) -> dict:
        return {
            "model": self.model, "reason": self.reason,
            "candidates": [
                {"model": c.model, "score": round(c.score, 3), "strength": c.strength,
                 "loaded": c.loaded, "size_gb": c.size_gb}
                for c in self.ranked[:5]
            ],
        }


@dataclass(frozen=True)
class SelectionPolicy:
    swap_penalty: float = 0.15
    size_penalty_per_gb: float = 0.02
    memory_budget_gb: float = 0.0           # 0 = no limit
    allowlist: frozenset[str] = frozenset()  # empty = all installed


def select(
    task: str,
    catalog: CatalogSnapshot,
    registry: Registry,
    policy: SelectionPolicy,
    *,
    quality: bool = False,
    is_available=lambda model: True,
    require: frozenset[str] = frozenset(),
) -> Selection:
    """Rank installed models for `task`. `quality=True` (HIGH/LOCK on a quality route)
    applies the task's quality multipliers, so a bigger/unloaded model can win."""
    t = registry.tasks.get(task, {})
    size_mult = float(t.get("quality_size_mult" if quality else "size_mult", t.get("size_mult", 1.0)))
    swap_mult = float(t.get("quality_swap_mult" if quality else "swap_mult", t.get("swap_mult", 1.0)))

    ranked: list[Candidate] = []
    skipped: list[str] = []
    for name, info in catalog.installed.items():
        if not info.generates:
            continue
        if policy.allowlist and name not in policy.allowlist and _base_tag(name) not in policy.allowlist:
            continue
        if policy.memory_budget_gb and info.size_gb * 1.2 > policy.memory_budget_gb:
            skipped.append(f"{name}(too big)")
            continue
        if require and not require <= info.capabilities:
            skipped.append(f"{name}(no {','.join(sorted(require - info.capabilities))})")
            continue
        if not is_available(name):
            skipped.append(f"{name}(circuit open)")
            continue
        strength = registry.strength(name, task)
        loaded = name in catalog.loaded
        score = (
            strength
            - (0.0 if loaded else policy.swap_penalty * swap_mult)
            - policy.size_penalty_per_gb * size_mult * info.size_gb
        )
        ranked.append(Candidate(name, score, strength, loaded, info.size_gb))

    ranked.sort(key=lambda c: (-c.score, c.size_gb, c.model))
    if not ranked:
        return Selection(None, [], "no eligible installed model" + (f"; skipped {skipped}" if skipped else ""))
    best = ranked[0]
    reason = (f"task={task}{' quality' if quality else ''} strength={best.strength:.2f} "
              f"{'loaded' if best.loaded else 'not loaded'} size={best.size_gb:.1f}GB")
    if len(ranked) > 1:
        reason += f" (beat {ranked[1].model} {ranked[1].score:.2f})"
    return Selection(best.model, ranked, reason)


def think_param(route_think: bool | None, info: ModelInfo | None, registry_mode: bool) -> bool | None:
    """Value for Ollama's top-level `think` field, or None to omit it.

    Ollama ignores `options.think`; only the top-level field works, and sending
    think=true to a model without thinking support is a 400. So: only send it when we
    know the model can think. In registry mode a route that doesn't ask for thinking gets
    think=false explicitly (qwen3 otherwise thinks by default, e.g. 45 s for '3x+7=22').
    """
    if info is None or not info.thinking:
        return None
    if route_think is not None:
        return route_think
    return False if registry_mode else None
