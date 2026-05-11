from __future__ import annotations

from router.preprocess import _clean, _extract_last_user_text, preprocess
from router.trace import RouteTrace


def test_extract_last_user_text_prefers_last_user_string():
    body = {
        "messages": [
            {"role": "user", "content": "first"},
            {"role": "assistant", "content": "reply"},
            {"role": "user", "content": "last"},
        ]
    }

    assert _extract_last_user_text(body) == "last"


def test_extract_last_user_text_joins_text_parts():
    body = {
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "hello"},
                    {"type": "image", "image_url": "ignored"},
                    {"type": "text", "text": "world"},
                ],
            }
        ]
    }

    assert _extract_last_user_text(body) == "hello world"


def test_clean_strips_html_collapses_whitespace_and_lowercases():
    assert _clean("  <b>Hello</b>\nWORLD   ") == "hello world"


def test_preprocess_sets_structural_flags_and_trace_preview():
    body = {
        "messages": [
            {
                "role": "user",
                "content": "Traceback (most recent call last):\n```python\nSELECT * FROM users\n```\nSee https://example.com and compute 2 + 2",
            }
        ]
    }
    trace = RouteTrace()

    ctx = preprocess(body, trace)

    assert ctx.has_traceback is True
    assert ctx.has_code_block is True
    assert ctx.has_url is True
    assert ctx.has_sql is True
    assert ctx.has_numbers is True
    assert ctx.has_math_expr is True
    assert trace.query_preview.startswith("traceback")

