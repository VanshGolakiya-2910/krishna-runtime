from __future__ import annotations

import pytest

from router.router import _make_plan, classify
from router.trace import RouteTrace
from tests.helpers import build_chat_body


@pytest.mark.asyncio
async def test_classify_empty_messages_returns_general_high():
    plan = await classify({"messages": []})

    assert plan.route == "GENERAL"
    assert plan.confidence_band == "HIGH"


@pytest.mark.asyncio
async def test_classify_non_string_message_content_from_parts():
    body = {
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "what's the latest postgres release"},
                    {"type": "image", "image_url": "ignored"},
                ],
            }
        ]
    }

    plan = await classify(body)

    assert plan.route == "SEARCH"


def test_make_plan_uses_advanced_reasoning_model_for_high_band(monkeypatch):
    emitted = {}
    monkeypatch.setattr("router.router.emit", lambda trace, start: emitted.setdefault("trace", trace))

    plan, _ = _make_plan("REASONING", 0.6, "HIGH", "deterministic", RouteTrace(), 0.0, {})

    assert plan.route == "REASONING"
    assert plan.model == "qwen3:8b"


def test_make_plan_uses_basic_reasoning_model_for_medium_band(monkeypatch):
    monkeypatch.setattr("router.router.emit", lambda trace, start: None)

    plan, _ = _make_plan("REASONING", 0.3, "MEDIUM", "deterministic", RouteTrace(), 0.0, {})

    assert plan.model == "qwen3:4b"


@pytest.mark.asyncio
async def test_classify_mixed_creative_vs_coding_prefers_creative():
    plan = await classify(build_chat_body("write a script for a stage play about hackers", stream=False))

    assert plan.route == "CREATIVE"


@pytest.mark.asyncio
async def test_classify_false_positive_guard_for_weather_metaphor():
    plan = await classify(build_chat_body("it was a stormy debate and somehow finance won", stream=False))

    assert plan.route == "GENERAL"


@pytest.mark.asyncio
async def test_classify_uses_semantic_layer_only_for_medium_band(monkeypatch):
    calls = {"score": 0, "apply": 0}

    monkeypatch.setattr("router.router.preprocess", lambda body, trace: type("Ctx", (), {"cleaned_text": "query"})())
    monkeypatch.setattr("router.router.check_locks", lambda ctx, trace: None)
    monkeypatch.setattr("router.router.score_structure", lambda ctx, trace: {})
    monkeypatch.setattr("router.router.score_intents", lambda ctx, trace: ({"SEARCH": 0.5}, {"SEARCH": 0.5}))
    monkeypatch.setattr("router.router.score_domains", lambda ctx, trace: {"SEARCH": 0.1})
    monkeypatch.setattr("router.router.compute_context_bias", lambda body, trace, window_size: {"SEARCH": 0.0})
    monkeypatch.setattr("router.router.compute_conflicts", lambda intent_scores, trace, raw_intent_scores: {"SEARCH": 0.0})
    monkeypatch.setattr("router.router.compute_confidence", lambda **kwargs: ("SEARCH", 0.25, "MEDIUM"))
    monkeypatch.setattr("router.router._make_plan", lambda route, confidence, band, method, trace, start, scores: ((route, confidence, band), None))
    monkeypatch.setattr("router.router.settings", type("S", (), {"SEMANTIC_ENABLED": True, "SEMANTIC_V2_ENABLED": False, "LLM_CLASSIFIER_ENABLED": False, "RERANKER_ENABLED": False, "LEARNED_ROUTER_ENABLED": False, "DASHBOARD_ENABLED": False, "TASK_ROUTES_ENABLED": False, "FINETUNED_ROUTER_ENABLED": False, "CONTEXT_WINDOW_SIZE": 5, "CONFIDENCE_HIGH": 0.40, "CONFIDENCE_MEDIUM": 0.20, "SHADOW_ROUTER_ENABLED": False})())

    def fake_score_semantic(text, trace):
        calls["score"] += 1
        return {"SEARCH": 0.8}

    def fake_apply(route, confidence, band, sem_scores, trace):
        calls["apply"] += 1
        return "SEARCH", 0.4, "HIGH"

    monkeypatch.setattr("router.router.score_semantic", fake_score_semantic)
    monkeypatch.setattr("router.router.apply_semantic_adjustment", fake_apply)

    result = await classify(build_chat_body("latest postgres?", stream=False))

    assert result == ("SEARCH", 0.4, "HIGH")
    assert calls == {"score": 1, "apply": 1}


@pytest.mark.asyncio
async def test_classify_skips_semantic_layer_for_high_band(monkeypatch):
    monkeypatch.setattr("router.router.preprocess", lambda body, trace: type("Ctx", (), {"cleaned_text": "query"})())
    monkeypatch.setattr("router.router.check_locks", lambda ctx, trace: None)
    monkeypatch.setattr("router.router.score_structure", lambda ctx, trace: {})
    monkeypatch.setattr("router.router.score_intents", lambda ctx, trace: ({"SEARCH": 0.9}, {"SEARCH": 0.9}))
    monkeypatch.setattr("router.router.score_domains", lambda ctx, trace: {"SEARCH": 0.2})
    monkeypatch.setattr("router.router.compute_context_bias", lambda body, trace, window_size: {"SEARCH": 0.0})
    monkeypatch.setattr("router.router.compute_conflicts", lambda intent_scores, trace, raw_intent_scores: {"SEARCH": 0.0})
    monkeypatch.setattr("router.router.compute_confidence", lambda **kwargs: ("SEARCH", 0.6, "HIGH"))
    monkeypatch.setattr("router.router._make_plan", lambda route, confidence, band, method, trace, start, scores: (band, None))
    monkeypatch.setattr("router.router.settings", type("S", (), {"SEMANTIC_ENABLED": True, "SEMANTIC_V2_ENABLED": False, "LLM_CLASSIFIER_ENABLED": False, "RERANKER_ENABLED": False, "LEARNED_ROUTER_ENABLED": False, "DASHBOARD_ENABLED": False, "TASK_ROUTES_ENABLED": False, "FINETUNED_ROUTER_ENABLED": False, "CONTEXT_WINDOW_SIZE": 5, "CONFIDENCE_HIGH": 0.40, "CONFIDENCE_MEDIUM": 0.20, "SHADOW_ROUTER_ENABLED": False})())

    monkeypatch.setattr("router.router.score_semantic", lambda text, trace: (_ for _ in ()).throw(AssertionError("semantic should not run")))

    result = await classify(build_chat_body("latest postgres?", stream=False))

    assert result == "HIGH"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("prompt", "expected_route"),
    [
        ("what's the latest AI news today", "SEARCH"),
        ("help me debug this login bug", "CODING"),
        ("do I need an umbrella tomorrow", "WEATHER"),
        ("what is 45% of 320", "MATH"),
    ],
)
async def test_classify_common_routes(prompt, expected_route):
    plan = await classify(build_chat_body(prompt, stream=False))

    assert plan.route == expected_route
