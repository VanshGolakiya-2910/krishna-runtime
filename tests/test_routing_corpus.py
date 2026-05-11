from __future__ import annotations

import pytest

from tests.data.routing_prompts import CONTEXTUAL_ROUTING_CASES, ROUTE_GROUPS, ROUTING_CASES
from tests.helpers import build_chat_body


def test_routing_corpus_has_broad_route_coverage():
    routes = {case["route"] for case in ROUTING_CASES} | {case["route"] for case in CONTEXTUAL_ROUTING_CASES}

    assert routes == {"GENERAL", "CODING", "MATH", "CREATIVE", "REASONING", "SEARCH", "WEATHER"}


def test_routing_corpus_has_serious_volume():
    assert len(ROUTING_CASES) >= 150
    assert len(CONTEXTUAL_ROUTING_CASES) >= 20
    for route, cases in ROUTE_GROUPS.items():
        assert len(cases) >= 20, route


def test_routing_corpus_contains_human_entropy_signals():
    prompts = [case["prompt"] for case in ROUTING_CASES]

    assert any("?" in prompt for prompt in prompts)
    assert any("lol" in prompt.lower() or "nah" in prompt.lower() or "pls" in prompt.lower() for prompt in prompts)
    assert any("\n" in prompt for prompt in prompts)
    assert any(len(prompt.split()) > 12 for prompt in prompts)
    assert any("I" in prompt or "i " in prompt.lower() for prompt in prompts)
    assert any("today" in prompt.lower() or "tomorrow" in prompt.lower() or "currently" in prompt.lower() for prompt in prompts)
    assert any("storm" in prompt.lower() or "sunny" in prompt.lower() or "temperature" in prompt.lower() for prompt in prompts)
    assert any("script" in prompt.lower() for prompt in prompts)
    assert any("traceback" in prompt.lower() or "```" in prompt for prompt in prompts)


def test_contextual_corpus_has_history_for_every_case():
    assert all(case.get("history") for case in CONTEXTUAL_ROUTING_CASES)
    assert all(len(case["history"]) >= 2 for case in CONTEXTUAL_ROUTING_CASES)
