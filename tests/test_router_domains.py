from __future__ import annotations

from router.domains import score_domains
from router.preprocess import QueryContext
from router.trace import RouteTrace


def _ctx(text: str) -> QueryContext:
    return QueryContext(
        raw_text=text,
        cleaned_text=text.lower(),
        tokens=text.lower().split(),
        has_code_block=False,
        has_url=False,
        has_numbers=False,
        has_traceback=False,
        has_math_expr=False,
        has_sql=False,
        message_length=len(text.split()),
    )


def test_score_domains_caps_after_three_hits():
    scores = score_domains(_ctx("python fastapi docker postgres react redis"), RouteTrace())

    assert scores["CODING"] == 1.0


def test_score_domains_keeps_ambiguous_general_when_no_terms_match():
    scores = score_domains(_ctx("I need a break and a snack"), RouteTrace())

    assert all(value == 0.0 for value in scores.values())


def test_score_domains_tracks_multiple_routes_without_overriding_intent():
    scores = score_domains(_ctx("story about a programmer using python in a startup"), RouteTrace())

    assert scores["CREATIVE"] > 0
    assert scores["CODING"] > 0

