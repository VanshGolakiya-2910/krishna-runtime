"""Phase 5.5: task routes + live-info need (TASK_ROUTES_ENABLED)."""
from __future__ import annotations

import pytest

from pipeline.tool_client import ToolPolicy
from router.live import fold_probs, fold_route

PROBS = {"CODING": 0.01, "CREATIVE": 0.01, "GENERAL": 0.054, "MATH": 0.503, "REASONING": 0.03,
         "SEARCH": 0.395, "WEATHER": 0.008}


def test_fold_probs_moves_live_mass_to_general_and_flags_need():
    task, live, p = fold_probs(PROBS, 0.4)
    assert set(task) == {"CODING", "CREATIVE", "GENERAL", "MATH", "REASONING"}
    assert task["GENERAL"] == pytest.approx(0.054 + 0.395 + 0.008)
    assert sum(task.values()) == pytest.approx(sum(PROBS.values()))
    assert live == "web" and p == pytest.approx(0.403)
    assert fold_probs(PROBS, 0.5)[1] is None


def test_fold_probs_picks_weather_kind():
    probs = dict(PROBS, SEARCH=0.1, WEATHER=0.7, MATH=0.1)
    assert fold_probs(probs, 0.5)[1] == "weather"


@pytest.mark.parametrize("route,expected", [
    ("SEARCH", ("GENERAL", "web")), ("WEATHER", ("GENERAL", "weather")), ("CODING", ("CODING", None)),
])
def test_fold_route(route, expected):
    assert fold_route(route) == expected


def test_policy_merges_live_tools_into_task_route():
    p = ToolPolicy.load("config/tool_policy.yaml")
    math_web = p.for_request("MATH", "web")
    assert math_web.tools[0] == "calculator" and "web_search" in math_web.tools
    assert math_web.required and math_web.fallback_tool == "web_search"
    assert "calculator" in math_web.hint and "web_search" in math_web.hint
    # GENERAL's own tool is link-only, so its fetch hint isn't added to a plain live question
    gen_weather = p.for_request("GENERAL", "weather")
    assert "get_weather" in gen_weather.tools and "fetch_url" in gen_weather.url_only
    assert "fetch_url" not in gen_weather.hint
    # CREATIVE has no tools of its own: the live policy alone
    assert p.for_request("CREATIVE", "web").tools == p.for_route("SEARCH").tools
    # no live need → the route's own policy, unchanged
    assert p.for_request("MATH") == p.for_route("MATH")
    assert p.for_request("CREATIVE") is None


@pytest.mark.asyncio
async def test_classify_task_routes_on(monkeypatch):
    from config.settings import settings
    from router.router import classify
    from tests.helpers import build_chat_body

    monkeypatch.setattr(settings, "TASK_ROUTES_ENABLED", True)
    plan = await classify(build_chat_body("do I need an umbrella in Mumbai tomorrow", stream=False))
    assert plan.route == "GENERAL" and plan.live == "weather"
    assert plan._trace_dict["live"] == "weather"
    plan = await classify(build_chat_body("help me debug this login bug", stream=False))
    assert plan.route == "CODING" and plan.live is None


@pytest.mark.asyncio
async def test_classify_task_routes_off_is_unchanged(monkeypatch):
    from config.settings import settings
    from router.router import classify
    from tests.helpers import build_chat_body

    monkeypatch.setattr(settings, "TASK_ROUTES_ENABLED", False)
    plan = await classify(build_chat_body("do I need an umbrella tomorrow", stream=False))
    assert plan.route == "WEATHER" and getattr(plan, "live", None) is None


@pytest.mark.asyncio
async def test_prepare_offers_task_plus_live_tools(monkeypatch):
    from pipeline import tool_loop
    monkeypatch.setattr(tool_loop.settings, "TOOL_MODE", "resolve")       # mode A: no schema fetch
    body = {"model": "llama3.2:3b", "messages": [{"role": "user", "content": "who won the final and what was the score?"}]}
    ctx = {"ollama": None}
    await tool_loop.prepare(body, "MATH", ctx, live="web")
    offer = ctx["tools_v2"]
    assert offer.candidates == ("calculator", "web_search", "datetime")    # fetch_url: no link in the message
    assert offer.policy.required and offer.policy.fallback_tool == "web_search"
    ctx = {"ollama": None}
    await tool_loop.prepare(body, "MATH", ctx)                              # no live need → MATH alone
    assert ctx["tools_v2"].candidates == ("calculator",)
