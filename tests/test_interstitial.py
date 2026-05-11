"""Tests for pipeline/interstitial.py — streaming interstitials."""
from __future__ import annotations

import json

import pytest

from pipeline.interstitial import make_chunk, should_emit, INTERSTITIALS


def test_make_chunk_returns_valid_ndjson():
    raw = make_chunk("llama3.2:3b", "Searching the web...\n\n")
    data = json.loads(raw.decode())
    assert data["model"] == "llama3.2:3b"
    assert data["message"]["role"] == "assistant"
    assert data["message"]["content"] == "Searching the web...\n\n"
    assert data["done"] is False
    assert raw.endswith(b"\n")


def test_make_chunk_different_text():
    raw = make_chunk("qwen3:8b", "Thinking...\n\n")
    data = json.loads(raw.decode())
    assert data["message"]["content"] == "Thinking...\n\n"
    assert data["model"] == "qwen3:8b"


def test_should_emit_reflects_setting(monkeypatch):
    from config.settings import settings
    monkeypatch.setattr(settings, "INTERSTITIAL_ENABLED", True)
    assert should_emit() is True

    monkeypatch.setattr(settings, "INTERSTITIAL_ENABLED", False)
    assert should_emit() is False


def test_interstitials_dict_has_expected_keys():
    assert "web_search" in INTERSTITIALS
    assert "get_weather" in INTERSTITIALS
    assert "tool_call" in INTERSTITIALS
    assert "thinking" in INTERSTITIALS
    assert "fallback" in INTERSTITIALS


def test_all_interstitials_end_with_double_newline():
    for key, text in INTERSTITIALS.items():
        assert text.endswith("\n\n"), f"{key} should end with \\n\\n"
