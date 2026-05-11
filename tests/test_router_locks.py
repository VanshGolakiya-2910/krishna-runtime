from __future__ import annotations

import pytest

from router.locks import check_locks
from router.preprocess import QueryContext
from router.trace import RouteTrace


def _ctx(text: str) -> QueryContext:
    return QueryContext(
        raw_text=text,
        cleaned_text=text.lower(),
        tokens=text.lower().split(),
        has_code_block="```" in text,
        has_url=False,
        has_numbers=any(ch.isdigit() for ch in text),
        has_traceback="traceback" in text.lower(),
        has_math_expr="+" in text or "*" in text,
        has_sql="select" in text.lower(),
        message_length=len(text.split()),
    )


@pytest.mark.parametrize(
    ("text", "route", "lock_name"),
    [
        ("Traceback (most recent call last):\nValueError: nope", "CODING", "python_traceback"),
        ("at renderCard (/src/ui.js:10:5)", "CODING", "js_stack_trace"),
        ("```python\nprint('hi')\n```", "CODING", "fenced_code_block"),
        ("SELECT id FROM users", "CODING", "sql_dml"),
        ("$ git status", "CODING", "shell_prompt"),
        ("42 * 7 / 3", "MATH", "bare_arithmetic"),
    ],
)
def test_check_locks_matches_expected_patterns(text, route, lock_name):
    result = check_locks(_ctx(text), RouteTrace())

    assert result == (route, lock_name)


@pytest.mark.parametrize(
    "text",
    [
        "RTX 4090 + Ryzen 9950X build",
        "C++/Python interoperability",
        "stormy debate in the room",
        "my script for the school play",
    ],
)
def test_check_locks_avoids_false_positives(text):
    assert check_locks(_ctx(text), RouteTrace()) is None

