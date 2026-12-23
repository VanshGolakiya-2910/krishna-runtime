from __future__ import annotations

import pytest

from pipeline.stages import ManualOverrideStage, _extract_model_prefix
from router.planner import ExecutionPlan
from tests.helpers import build_chat_body, build_generate_body


@pytest.fixture
def stage():
    return ManualOverrideStage()


# ── Message prefix: /api/chat ────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_prefix_override_chat(stage):
    body = build_chat_body("/qwen3:4b What is Python?")
    plan = await stage.run(body, None, {})

    assert isinstance(plan, ExecutionPlan)
    assert plan.model == "qwen3:4b"
    assert plan.route == "OVERRIDE"
    assert plan.confidence_band == "LOCK"
    assert plan.method == "manual_prefix"
    assert body["messages"][-1]["content"] == "What is Python?"


@pytest.mark.asyncio
async def test_prefix_override_model_only(stage):
    body = build_chat_body("/qwen3:4b")
    plan = await stage.run(body, None, {})

    assert isinstance(plan, ExecutionPlan)
    assert plan.model == "qwen3:4b"
    assert body["messages"][-1]["content"] == ""


@pytest.mark.asyncio
async def test_prefix_no_colon_ignored(stage):
    body = build_chat_body("/hello how are you")
    plan = await stage.run(body, None, {})

    assert plan is None
    assert body["messages"][-1]["content"] == "/hello how are you"


@pytest.mark.asyncio
async def test_no_prefix_passes_through(stage):
    body = build_chat_body("What is Python?")
    plan = await stage.run(body, None, {})

    assert plan is None


@pytest.mark.asyncio
async def test_prefix_with_leading_whitespace(stage):
    body = build_chat_body("  /llama3.2:3b explain decorators")
    plan = await stage.run(body, None, {})

    assert isinstance(plan, ExecutionPlan)
    assert plan.model == "llama3.2:3b"
    assert body["messages"][-1]["content"] == "explain decorators"


# ── Message prefix: /api/generate ────────────────────────────────────────────


@pytest.mark.asyncio
async def test_prefix_override_generate(stage):
    body = build_generate_body("/qwen3:4b What is Python?")
    plan = await stage.run(body, None, {})

    assert isinstance(plan, ExecutionPlan)
    assert plan.model == "qwen3:4b"
    assert plan.method == "manual_prefix"
    assert body["prompt"] == "What is Python?"


@pytest.mark.asyncio
async def test_prefix_generate_no_colon_ignored(stage):
    body = build_generate_body("/hello world")
    plan = await stage.run(body, None, {})

    assert plan is None
    assert body["prompt"] == "/hello world"


# ── API body field: krishna_model ────────────────────────────────────────────


@pytest.mark.asyncio
async def test_api_override_chat(stage):
    body = build_chat_body("What is Python?")
    body["krishna_model"] = "qwen3:4b"
    plan = await stage.run(body, None, {})

    assert isinstance(plan, ExecutionPlan)
    assert plan.model == "qwen3:4b"
    assert plan.route == "OVERRIDE"
    assert plan.method == "manual_api"
    assert "krishna_model" not in body


@pytest.mark.asyncio
async def test_api_override_generate(stage):
    body = build_generate_body("solve x^2=4")
    body["krishna_model"] = "qwen2-math:1.5b"
    plan = await stage.run(body, None, {})

    assert isinstance(plan, ExecutionPlan)
    assert plan.model == "qwen2-math:1.5b"
    assert plan.method == "manual_api"
    assert "krishna_model" not in body


@pytest.mark.asyncio
async def test_api_override_takes_precedence_over_prefix(stage):
    body = build_chat_body("/llama3.2:3b hello")
    body["krishna_model"] = "qwen3:4b"
    plan = await stage.run(body, None, {})

    assert plan.model == "qwen3:4b"
    assert plan.method == "manual_api"
    assert body["messages"][-1]["content"] == "/llama3.2:3b hello"


# ── applies() ────────────────────────────────────────────────────────────────


def test_applies_when_no_plan(stage):
    assert stage.applies({}, None) is True


def test_does_not_apply_when_plan_exists(stage):
    plan = ExecutionPlan(
        route="GENERAL", confidence=0.5, confidence_band="HIGH",
        model="x", temperature=0.7, system_prompt=None,
        memory_mode="standard", method="deterministic",
    )
    assert stage.applies({}, plan) is False


# ── _extract_model_prefix edge cases ─────────────────────────────────────────


def test_extract_skips_non_user_messages():
    body = {
        "messages": [
            {"role": "assistant", "content": "/qwen3:4b sure"},
            {"role": "user", "content": "hello"},
        ]
    }
    assert _extract_model_prefix(body) is None


def test_extract_only_checks_last_user_message():
    body = {
        "messages": [
            {"role": "user", "content": "/qwen3:4b first"},
            {"role": "assistant", "content": "ok"},
            {"role": "user", "content": "second message"},
        ]
    }
    assert _extract_model_prefix(body) is None
    assert body["messages"][0]["content"] == "/qwen3:4b first"
