from __future__ import annotations

import pytest

from pipeline import context_selector
from pipeline.context_selector import trim


# ── Helpers ────────────────────────────────────────────────────────────────────

def _make_body(*roles: str, with_system: bool = False) -> dict:
    """Build a body whose messages have the given roles in order."""
    messages = []
    if with_system:
        messages.append({"role": "system", "content": "sys"})
    for i, role in enumerate(roles):
        messages.append({"role": role, "content": f"msg-{i}"})
    return {"messages": messages}


def _roles(body: dict) -> list[str]:
    return [m["role"] for m in body["messages"]]


# ── off mode ───────────────────────────────────────────────────────────────────

def test_off_strips_history_keeps_last_user():
    body = _make_body("user", "assistant", "user", "assistant", "user")
    trim(body, "off")
    assert _roles(body) == ["user"]
    assert body["messages"][0]["content"] == "msg-4"


def test_off_preserves_system_plus_last_user():
    body = _make_body("user", "assistant", "user", with_system=True)
    trim(body, "off")
    assert _roles(body) == ["system", "user"]
    assert body["messages"][1]["content"] == "msg-2"


def test_off_single_user_message_unchanged():
    body = _make_body("user")
    trim(body, "off")
    assert _roles(body) == ["user"]


def test_off_no_user_message_results_in_empty_rest():
    body = {"messages": [{"role": "system", "content": "sys"}]}
    trim(body, "off")
    assert _roles(body) == ["system"]


# ── standard mode ─────────────────────────────────────────────────────────────

def test_standard_trims_to_window(monkeypatch):
    monkeypatch.setattr(context_selector.settings, "CONTEXT_WINDOW_STANDARD", 4)
    # 8 non-system messages; expect last 4 kept
    body = _make_body(*["user", "assistant"] * 4)
    trim(body, "standard")
    assert len(body["messages"]) == 4
    assert body["messages"][0]["content"] == "msg-4"


def test_standard_preserves_system_when_trimming(monkeypatch):
    monkeypatch.setattr(context_selector.settings, "CONTEXT_WINDOW_STANDARD", 2)
    body = _make_body("user", "assistant", "user", "assistant", "user", with_system=True)
    trim(body, "standard")
    assert body["messages"][0]["role"] == "system"
    assert len(body["messages"]) == 3   # system + 2 trimmed


def test_standard_short_history_passes_through_unchanged(monkeypatch):
    monkeypatch.setattr(context_selector.settings, "CONTEXT_WINDOW_STANDARD", 10)
    body = _make_body("user", "assistant", "user")
    original_messages = list(body["messages"])
    trim(body, "standard")
    assert body["messages"] == original_messages


# ── extended mode ─────────────────────────────────────────────────────────────

def test_extended_trims_to_larger_window(monkeypatch):
    monkeypatch.setattr(context_selector.settings, "CONTEXT_WINDOW_EXTENDED", 6)
    body = _make_body(*["user", "assistant"] * 5)  # 10 messages
    trim(body, "extended")
    assert len(body["messages"]) == 6
    assert body["messages"][0]["content"] == "msg-4"


def test_extended_preserves_system(monkeypatch):
    monkeypatch.setattr(context_selector.settings, "CONTEXT_WINDOW_EXTENDED", 4)
    body = _make_body("user", "assistant", "user", "assistant", "user", "assistant", with_system=True)
    trim(body, "extended")
    assert body["messages"][0]["role"] == "system"
    assert len(body["messages"]) == 5   # system + 4


# ── edge cases ────────────────────────────────────────────────────────────────

def test_no_messages_key_returns_unchanged():
    body = {"model": "qwen3:4b", "prompt": "hello"}
    trim(body, "off")
    assert "messages" not in body


def test_empty_messages_returns_unchanged():
    body = {"messages": []}
    trim(body, "standard")
    assert body["messages"] == []


def test_unknown_memory_mode_passes_through():
    body = _make_body("user", "assistant", "user", "assistant", "user")
    original = list(body["messages"])
    trim(body, "whatever")
    assert body["messages"] == original


def test_trim_returns_same_dict():
    body = _make_body("user")
    result = trim(body, "off")
    assert result is body
