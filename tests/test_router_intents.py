from __future__ import annotations

import pytest

from router.intents import score_intents
from router.preprocess import QueryContext
from router.trace import RouteTrace


def _ctx(text: str) -> QueryContext:
    return QueryContext(
        raw_text=text,
        cleaned_text=text.lower(),
        tokens=text.lower().split(),
        has_code_block=False,
        has_url=False,
        has_numbers=any(ch.isdigit() for ch in text),
        has_traceback=False,
        has_math_expr=False,
        has_sql=False,
        message_length=len(text.split()),
    )


@pytest.mark.parametrize(
    ("text", "route"),
    [
        ("write a Python function to validate emails", "CODING"),
        ("debug this login error in my script", "CODING"),
        ("write a short story about a lonely train station", "CREATIVE"),
        ("draft an apology email to a client", "CREATIVE"),
        ("solve this equation for x", "MATH"),
        ("what is 18% of 2350", "MATH"),
        ("compare Redis versus Postgres for job queues", "REASONING"),
        ("should I use GraphQL here", "REASONING"),
        ("latest release news for FastAPI", "SEARCH"),
        ("look up current documentation on OAuth", "SEARCH"),
        ("what's the weather in London tomorrow", "WEATHER"),
        ("do I need an umbrella tomorrow", "WEATHER"),
    ],
)
def test_score_intents_returns_dominant_route(text, route):
    normalized, raw = score_intents(_ctx(text), RouteTrace())

    assert normalized[route] > 0
    assert max(normalized, key=normalized.get) == route
    assert raw[route] >= normalized[route]


def test_score_intents_creative_story_about_programmer_beats_coding():
    normalized, raw = score_intents(_ctx("write a story about a programmer debugging servers"), RouteTrace())

    assert normalized["CREATIVE"] >= normalized["CODING"]
    assert raw["CREATIVE"] >= raw["CODING"]

