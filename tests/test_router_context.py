from __future__ import annotations

from router.context import compute_context_bias
from router.trace import RouteTrace


def test_compute_context_bias_ignores_assistant_messages_and_uses_user_history():
    body = {
        "messages": [
            {"role": "user", "content": "write a Python function for csv parsing"},
            {"role": "assistant", "content": "Here is one version."},
            {"role": "assistant", "content": "Extra assistant chatter should not matter."},
            {"role": "user", "content": "just one more tweak"},
        ]
    }

    scores = compute_context_bias(body, RouteTrace())

    assert scores["CODING"] > 0
    assert scores["GENERAL"] == 0.0


def test_compute_context_bias_weights_recent_messages_more_heavily():
    body = {
        "messages": [
            {"role": "user", "content": "write a poem about rain"},
            {"role": "assistant", "content": "okay"},
            {"role": "user", "content": "compare redis versus postgres"},
            {"role": "assistant", "content": "okay"},
            {"role": "user", "content": "what now"},
        ]
    }

    scores = compute_context_bias(body, RouteTrace())

    assert scores["REASONING"] > scores["CREATIVE"]


def test_compute_context_bias_returns_zeroes_without_history():
    body = {"messages": [{"role": "user", "content": "hello"}]}

    scores = compute_context_bias(body, RouteTrace())

    assert all(value == 0.0 for value in scores.values())

