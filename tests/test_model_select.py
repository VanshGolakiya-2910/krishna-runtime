"""Phase 3 model selection: scoring, budget/allowlist/circuit filters, think policy, chains."""
from __future__ import annotations

from pathlib import Path

import pytest

from pipeline.model_select import (
    CatalogSnapshot, ModelInfo, Registry, SelectionPolicy, select, think_param,
)

REGISTRY = Registry(
    default_strength=0.3,
    tasks={"reasoning": {"quality_size_mult": 0.0, "quality_swap_mult": 0.3}, "title": {"size_mult": 4.0, "swap_mult": 2.0}},
    strengths={
        "small:1b":  {"general": 0.5, "coding": 0.3, "reasoning": 0.4, "title": 0.6},
        "coder:2b":  {"general": 0.3, "coding": 0.7, "reasoning": 0.3, "title": 0.3},
        "big:8b":    {"general": 0.8, "coding": 0.7, "reasoning": 0.85, "title": 0.6},
    },
)
THINK = frozenset({"completion", "thinking"})
PLAIN = frozenset({"completion"})


def _catalog(loaded=()):
    return CatalogSnapshot(
        installed={
            "small:1b": ModelInfo("small:1b", 1.0, PLAIN),
            "coder:2b": ModelInfo("coder:2b", 1.5, PLAIN),
            "big:8b": ModelInfo("big:8b", 5.0, THINK),
            "embed:x": ModelInfo("embed:x", 0.3, frozenset({"embedding"})),
        },
        loaded=frozenset(loaded),
    )


POLICY = SelectionPolicy(swap_penalty=0.15, size_penalty_per_gb=0.02)


def test_specialist_wins_its_task():
    assert select("coding", _catalog(), REGISTRY, POLICY).model == "coder:2b"


def test_loaded_model_beats_slightly_better_unloaded_one():
    # big:8b general 0.8 - swap 0.15 - 0.10 size = 0.55 ; small:1b 0.5 - 0 - 0.02 = 0.48 → big still wins
    assert select("general", _catalog(loaded={"small:1b"}), REGISTRY, POLICY).model == "big:8b"
    # bigger swap penalty: loaded small model wins
    harsh = SelectionPolicy(swap_penalty=0.4, size_penalty_per_gb=0.02)
    assert select("general", _catalog(loaded={"small:1b"}), REGISTRY, harsh).model == "small:1b"


def test_quality_band_ignores_size_and_most_swap_cost():
    normal = select("reasoning", _catalog(loaded={"small:1b"}), REGISTRY, SelectionPolicy(swap_penalty=0.5))
    quality = select("reasoning", _catalog(loaded={"small:1b"}), REGISTRY, SelectionPolicy(swap_penalty=0.5), quality=True)
    assert normal.model == "small:1b"
    assert quality.model == "big:8b"


def test_title_prefers_small_fast_model():
    assert select("title", _catalog(), REGISTRY, POLICY).model == "small:1b"


def test_embedding_models_are_never_candidates():
    sel = select("general", _catalog(), REGISTRY, POLICY)
    assert "embed:x" not in [c.model for c in sel.ranked]


def test_memory_budget_excludes_models_that_dont_fit():
    sel = select("general", _catalog(), REGISTRY, SelectionPolicy(memory_budget_gb=4.0))
    assert "big:8b" not in sel.chain(10)


def test_allowlist_restricts_candidates():
    sel = select("general", _catalog(), REGISTRY, SelectionPolicy(allowlist=frozenset({"coder:2b"})))
    assert sel.chain(10) == ["coder:2b"]


def test_open_circuit_is_skipped_and_chain_is_ranked():
    sel = select("coding", _catalog(), REGISTRY, POLICY, is_available=lambda m: m != "coder:2b")
    assert sel.model == "big:8b"
    assert "coder:2b" not in sel.chain(10)


def test_unknown_model_gets_default_strength():
    cat = CatalogSnapshot(installed={"mystery:3b": ModelInfo("mystery:3b", 2.0, PLAIN)})
    sel = select("general", cat, REGISTRY, POLICY)
    assert sel.model == "mystery:3b" and sel.ranked[0].strength == 0.3


def test_nothing_eligible_returns_none_with_reason():
    sel = select("general", _catalog(), REGISTRY, SelectionPolicy(memory_budget_gb=0.1))
    assert sel.model is None and "no eligible" in sel.reason


@pytest.mark.parametrize("route_think,caps,registry_mode,expected", [
    (True,  THINK, True,  True),
    (False, THINK, True,  False),
    (None,  THINK, True,  False),     # registry: don't let qwen3 think unless the route asks
    (None,  THINK, False, None),      # pinned: leave model default alone
    (True,  PLAIN, True,  None),      # never send think to a non-thinking model (Ollama 400s)
    (True,  None,  True,  None),      # unknown capabilities → omit
])
def test_think_param(route_think, caps, registry_mode, expected):
    info = ModelInfo("m", 1.0, caps) if caps is not None else None
    assert think_param(route_think, info, registry_mode) == expected


def test_shipped_registry_parses_and_covers_every_route():
    from routes import RouteRegistry
    reg = Registry.load(Path("config/models.yaml"))
    tasks = {r.lower() for r in RouteRegistry.names()}
    assert tasks <= set(reg.tasks), f"tasks missing from models.yaml: {tasks - set(reg.tasks)}"
    for model, strengths in reg.strengths.items():
        assert set(strengths) <= set(reg.tasks), f"{model} has unknown tasks"
        assert all(0.0 <= v <= 1.0 for v in strengths.values()), model


def test_request_chain_overrides_static_fallback():
    from pipeline.fallback import _build_chain, set_request_chain
    set_request_chain(["coder:2b", "big:8b"])
    try:
        assert _build_chain("CODING", "coder:2b") == ["coder:2b", "big:8b"]
        assert _build_chain("CODING", "big:8b") == ["big:8b", "coder:2b"]
    finally:
        set_request_chain(None)
    assert _build_chain("CODING", "coder:2b")[0] == "coder:2b"


# ── Pipeline integration (ModelSwapStage + PromptBuilderStage) ───────────────

class _FakeCatalog:
    def __init__(self, snap):
        self._snap = snap

    async def refresh(self, client, force=False):
        return self._snap

    def info(self, model):
        return self._snap.installed.get(model) if self._snap else None


def _plan(route="MATH", band="HIGH", model="pinned:model", think=None):
    from router.planner import ExecutionPlan
    return ExecutionPlan(route=route, confidence=0.9, confidence_band=band, model=model, temperature=0.0,
                         system_prompt=None, memory_mode="standard", method="learned", think=think)


@pytest.fixture
def registry_mode(monkeypatch, tmp_path):
    import pipeline.stages as stages
    from config.settings import settings
    reg = tmp_path / "models.yaml"
    reg.write_text(
        "tasks: {math: {}, reasoning: {quality_size_mult: 0.0, quality_swap_mult: 0.3}, creative: {}}\n"
        "models:\n"
        "  big:8b: {strengths: {math: 0.9, reasoning: 0.9, creative: 0.5}}\n"
        "  small:1b: {strengths: {math: 0.4, reasoning: 0.4, creative: 0.6}}\n"
    )
    monkeypatch.setattr(settings, "MODEL_SELECTION", "registry")
    monkeypatch.setattr(settings, "MODEL_REGISTRY_PATH", str(reg))
    monkeypatch.setattr(settings, "MODEL_MEMORY_BUDGET_GB", 0.0)
    monkeypatch.setattr(settings, "MODEL_ALLOWLIST", "")
    monkeypatch.setattr(stages, "get_catalog", lambda: _FakeCatalog(_catalog()))
    return stages


@pytest.mark.asyncio
async def test_registry_mode_swaps_model_and_sets_top_level_think(registry_mode):
    stages = registry_mode
    plan, body = _plan(route="MATH", think=None), {"messages": [{"role": "user", "content": "x"}]}
    await stages.ModelSwapStage().run(body, plan, {"ollama": None})
    assert body["model"] == plan.model == "big:8b"
    await stages.PromptBuilderStage().run(body, plan, {})
    assert body["think"] is False                     # qwen3-style default thinking switched off
    assert "think" not in body["options"]


@pytest.mark.asyncio
async def test_registry_mode_respects_client_think(registry_mode):
    stages = registry_mode
    plan = _plan(route="MATH")
    body = {"messages": [{"role": "user", "content": "x"}], "options": {"think": True}}
    await stages.ModelSwapStage().run(body, plan, {"ollama": None})
    await stages.PromptBuilderStage().run(body, plan, {})
    assert body["think"] is True and "think" not in body["options"]


@pytest.mark.asyncio
async def test_registry_mode_never_sends_think_to_non_thinking_model(registry_mode):
    stages = registry_mode
    plan = _plan(route="CREATIVE", think=False)
    body = {"messages": [{"role": "user", "content": "x"}]}
    await stages.ModelSwapStage().run(body, plan, {"ollama": None})
    assert body["model"] == "small:1b"                # creative 0.6 > big's 0.5 − penalties
    await stages.PromptBuilderStage().run(body, plan, {})
    assert "think" not in body


@pytest.mark.asyncio
async def test_registry_mode_keeps_pinned_model_without_catalog(registry_mode, monkeypatch):
    stages = registry_mode
    monkeypatch.setattr(stages, "get_catalog", lambda: _FakeCatalog(None))
    plan, body = _plan(model="pinned:model"), {"messages": [{"role": "user", "content": "x"}]}
    await stages.ModelSwapStage().run(body, plan, {"ollama": None})
    assert body["model"] == "pinned:model"


@pytest.mark.asyncio
async def test_pinned_mode_is_unchanged(monkeypatch):
    import pipeline.stages as stages
    from config.settings import settings
    monkeypatch.setattr(settings, "MODEL_SELECTION", "pinned")
    plan, body = _plan(route="CREATIVE", model="qwen3:4b", think=False), {"messages": [{"role": "user", "content": "x"}]}
    await stages.ModelSwapStage().run(body, plan, {"ollama": None})
    await stages.PromptBuilderStage().run(body, plan, {})
    assert body["model"] == "qwen3:4b"
    assert body["options"]["think"] is False and "think" not in body   # legacy shape, bit-identical
