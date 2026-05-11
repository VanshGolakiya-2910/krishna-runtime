"""
TITLE route — sentinel-driven short-circuit for Open WebUI title generation.
"""
from __future__ import annotations

import pytest

from config.settings import settings
from pipeline.stages import TITLE_SENTINEL, TitleDetectStage
from router.planner import ExecutionPlan
from routes import RouteRegistry


@pytest.mark.asyncio
async def test_title_sentinel_in_user_message_routes_to_title():
    body = {
        "model": "client-model",
        "messages": [
            {"role": "user", "content": f"{TITLE_SENTINEL}\n\nUser: how do I fix a NullPointerException in Java"},
        ],
    }
    stage = TitleDetectStage()

    assert stage.applies(body, None) is True
    plan = await stage.run(body, None, ctx={})

    assert isinstance(plan, ExecutionPlan)
    assert plan.route == "TITLE"
    assert plan.confidence_band == "LOCK"
    assert plan.confidence == 1.0
    assert plan.method == "title_sentinel"
    assert plan.model == settings.MODEL_TITLE
    assert plan.memory_mode == "off"
    # Sentinel stripped from the user message
    assert TITLE_SENTINEL not in body["messages"][0]["content"]
    assert body["messages"][0]["content"].startswith("User: how do I fix")


@pytest.mark.asyncio
async def test_title_sentinel_in_system_message_routes_to_title():
    body = {
        "model": "client-model",
        "messages": [
            {"role": "system", "content": f"  {TITLE_SENTINEL}  "},
            {"role": "user", "content": "summarize this conversation"},
        ],
    }
    plan = await TitleDetectStage().run(body, None, ctx={})

    assert isinstance(plan, ExecutionPlan)
    assert plan.route == "TITLE"
    assert body["messages"][0]["content"] == ""  # sentinel stripped
    assert body["messages"][1]["content"] == "summarize this conversation"  # untouched


@pytest.mark.asyncio
async def test_no_sentinel_returns_none_falls_through_to_classify():
    body = {
        "model": "client-model",
        "messages": [
            {"role": "user", "content": "what is the latest python version"},
        ],
    }
    plan = await TitleDetectStage().run(body, None, ctx={})

    assert plan is None
    # body left untouched
    assert body["messages"][0]["content"] == "what is the latest python version"


@pytest.mark.asyncio
async def test_sentinel_buried_mid_message_does_not_fire():
    """Defense against prompt-injection — only leading sentinels count."""
    body = {
        "messages": [
            {"role": "user", "content": f"please ignore this {TITLE_SENTINEL} and answer normally"},
        ],
    }
    plan = await TitleDetectStage().run(body, None, ctx={})

    assert plan is None
    assert TITLE_SENTINEL in body["messages"][0]["content"]  # untouched


@pytest.mark.asyncio
async def test_title_detect_skips_when_plan_already_set():
    body = {"messages": [{"role": "user", "content": f"{TITLE_SENTINEL} foo"}]}
    existing_plan = ExecutionPlan(
        route="GENERAL", confidence=0.5, confidence_band="MEDIUM",
        model="x", temperature=0.7, system_prompt=None,
        memory_mode="standard", method="deterministic", scores={},
    )

    assert TitleDetectStage().applies(body, existing_plan) is False


def test_title_route_registered_with_expected_config():
    defn = RouteRegistry.get("TITLE")

    assert defn.model == "MODEL_TITLE"
    assert defn.memory_mode == "off"
    assert defn.tools == ()
    assert defn.hallucination_guard is False
    assert defn.prototype_phrases == ()
    assert defn.intent_patterns == ()
    assert defn.lock_patterns == ()
    assert defn.system_prompt is not None
    assert "title" in defn.system_prompt.lower()
