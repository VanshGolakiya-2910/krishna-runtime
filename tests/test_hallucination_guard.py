"""
Tests for pipeline/hallucination_guard.py (Phase 6).

Covers:
  - detect_uncertainty phrase matching
  - should_guard route + flag gating
  - _extract_content_text for /api/chat and /api/generate
  - _is_stream_done
  - _inject_search_context
  - guarded_stream: no-uncertainty path (flush + continue)
  - guarded_stream: uncertainty path (discard + retry with SearXNG context)
  - guarded_stream: short response that ends before buffer limit
  - guarded_non_stream: clean response pass-through
  - guarded_non_stream: uncertainty path → retry
"""
from __future__ import annotations

import json
from unittest.mock import AsyncMock, patch

import pytest

from pipeline import hallucination_guard as hg
from tests.helpers import FakeAsyncClient, FakeStreamResponse, collect_streaming_body


# ── detect_uncertainty ─────────────────────────────────────────────────────────

@pytest.mark.parametrize("text", [
    "I don't have access to real-time information.",
    "As of my knowledge cutoff, I cannot confirm this.",
    "My training data only goes up to early 2024.",
    "I cannot browse the internet.",
    "I'm unable to access current news.",
    "I don't have real-time data on stock prices.",
    "I don't have access to current events.",
])
def test_detect_uncertainty_positive(text):
    assert hg.detect_uncertainty(text) is True


@pytest.mark.parametrize("text", [
    "The capital of France is Paris.",
    "Python was created by Guido van Rossum.",
    "Here is a step-by-step solution to the equation.",
    "Water boils at 100°C at sea level.",
    "The quick brown fox jumps over the lazy dog.",
])
def test_detect_uncertainty_negative(text):
    assert hg.detect_uncertainty(text) is False


def test_detect_uncertainty_case_insensitive():
    assert hg.detect_uncertainty("AS OF MY KNOWLEDGE CUTOFF this is unknown.") is True


# ── should_guard ───────────────────────────────────────────────────────────────

@pytest.mark.parametrize("route", ["GENERAL", "REASONING"])
def test_should_guard_enabled_routes(monkeypatch, route):
    monkeypatch.setattr("pipeline.hallucination_guard.settings.HALLUCINATION_GUARD_ENABLED", True)
    assert hg.should_guard(route) is True


@pytest.mark.parametrize("route", ["CODING", "MATH", "CREATIVE", "SEARCH", "WEATHER"])
def test_should_guard_non_guarded_routes(monkeypatch, route):
    monkeypatch.setattr("pipeline.hallucination_guard.settings.HALLUCINATION_GUARD_ENABLED", True)
    assert hg.should_guard(route) is False


@pytest.mark.parametrize("route", ["GENERAL", "REASONING"])
def test_should_guard_disabled_flag(monkeypatch, route):
    monkeypatch.setattr("pipeline.hallucination_guard.settings.HALLUCINATION_GUARD_ENABLED", False)
    assert hg.should_guard(route) is False


# ── _extract_content_text ──────────────────────────────────────────────────────

def _make_chat_chunk(content: str, done: bool = False) -> bytes:
    data = {"model": "test", "message": {"role": "assistant", "content": content}, "done": done}
    return json.dumps(data).encode() + b"\n"


def _make_generate_chunk(response: str, done: bool = False) -> bytes:
    data = {"model": "test", "response": response, "done": done}
    return json.dumps(data).encode() + b"\n"


def test_extract_content_text_chat():
    chunk = _make_chat_chunk("Hello world")
    assert hg._extract_content_text(chunk, "/api/chat") == "Hello world"


def test_extract_content_text_generate():
    chunk = _make_generate_chunk("Hello world")
    assert hg._extract_content_text(chunk, "/api/generate") == "Hello world"


def test_extract_content_text_multiple_lines():
    chunk = _make_chat_chunk("foo") + _make_chat_chunk("bar")
    assert hg._extract_content_text(chunk, "/api/chat") == "foobar"


def test_extract_content_text_ignores_invalid_json():
    chunk = b"not json\n" + _make_chat_chunk("valid")
    assert hg._extract_content_text(chunk, "/api/chat") == "valid"


# ── _is_stream_done ────────────────────────────────────────────────────────────

def test_is_stream_done_true():
    chunk = _make_chat_chunk("", done=True)
    assert hg._is_stream_done(chunk) is True


def test_is_stream_done_false():
    chunk = _make_chat_chunk("partial text", done=False)
    assert hg._is_stream_done(chunk) is False


def test_is_stream_done_multi_line_last_is_done():
    chunk = _make_chat_chunk("text") + _make_chat_chunk("", done=True)
    assert hg._is_stream_done(chunk) is True


# ── _inject_search_context ─────────────────────────────────────────────────────

def test_inject_search_context_no_existing_system():
    body = {"messages": [{"role": "user", "content": "latest news"}]}
    enriched = hg._inject_search_context(body, "latest news", "[Result 1] ...")
    assert enriched["messages"][0]["role"] == "system"
    assert "<search_results>" in enriched["messages"][0]["content"]
    assert "[Result 1] ..." in enriched["messages"][0]["content"]
    assert enriched["messages"][1]["role"] == "user"


def test_inject_search_context_with_existing_system():
    body = {
        "messages": [
            {"role": "system", "content": "You are helpful."},
            {"role": "user", "content": "news"},
        ]
    }
    enriched = hg._inject_search_context(body, "news", "[Result]")
    assert enriched["messages"][0]["role"] == "system"
    assert "You are helpful." in enriched["messages"][0]["content"]
    assert "<search_results>" in enriched["messages"][0]["content"]


def test_inject_search_context_removes_tools():
    body = {
        "messages": [{"role": "user", "content": "q"}],
        "tools": [{"type": "function"}],
        "tool_choice": "auto",
    }
    enriched = hg._inject_search_context(body, "q", "results")
    assert "tools" not in enriched
    assert "tool_choice" not in enriched


def test_inject_search_context_does_not_mutate_original():
    body = {"messages": [{"role": "user", "content": "q"}]}
    hg._inject_search_context(body, "q", "results")
    assert len(body["messages"]) == 1  # original unchanged


# ── guarded_stream: no uncertainty (flush + continue) ─────────────────────────

@pytest.mark.asyncio
async def test_guarded_stream_no_uncertainty_streams_all_chunks(monkeypatch):
    monkeypatch.setattr("pipeline.hallucination_guard.settings.HALLUCINATION_BUFFER_CHARS", 50)

    chunks = [
        _make_chat_chunk("The capital of France is Paris."),
        _make_chat_chunk("It is a beautiful city.", done=True),
    ]
    client = FakeAsyncClient(stream_responses=[FakeStreamResponse(chunks)])
    body = {"messages": [{"role": "user", "content": "What is the capital of France?"}], "stream": True}

    collected = b""
    async for chunk in hg.guarded_stream(body, client, "/api/chat"):
        collected += chunk

    assert b"France is Paris" in collected
    assert b"beautiful city" in collected
    assert len(client.stream_calls) == 1  # no retry


@pytest.mark.asyncio
async def test_guarded_stream_no_uncertainty_short_response(monkeypatch):
    """Short response that ends before buffer limit — still streams correctly."""
    monkeypatch.setattr("pipeline.hallucination_guard.settings.HALLUCINATION_BUFFER_CHARS", 9999)

    chunks = [_make_chat_chunk("Short answer.", done=True)]
    client = FakeAsyncClient(stream_responses=[FakeStreamResponse(chunks)])
    body = {"messages": [{"role": "user", "content": "hello"}], "stream": True}

    collected = b""
    async for chunk in hg.guarded_stream(body, client, "/api/chat"):
        collected += chunk

    assert b"Short answer" in collected
    assert len(client.stream_calls) == 1


# ── guarded_stream: uncertainty (discard + retry) ─────────────────────────────

@pytest.mark.asyncio
async def test_guarded_stream_uncertainty_retries_with_search(monkeypatch):
    monkeypatch.setattr("pipeline.hallucination_guard.settings.HALLUCINATION_BUFFER_CHARS", 9999)

    uncertain_chunks = [
        _make_chat_chunk("I don't have access to real-time information about this.", done=True),
    ]
    retry_chunks = [
        _make_chat_chunk("Based on search results: the answer is 42.", done=True),
    ]
    client = FakeAsyncClient(stream_responses=[
        FakeStreamResponse(uncertain_chunks),
        FakeStreamResponse(retry_chunks),
    ])
    body = {"messages": [{"role": "user", "content": "latest AI news"}], "stream": True}

    mock_search = AsyncMock(return_value="[1] AI news result")
    with patch("pipeline.hallucination_guard.searxng_search", mock_search):
        collected = b""
        async for chunk in hg.guarded_stream(body, client, "/api/chat"):
            collected += chunk

    # Buffered uncertain response discarded; retry response streamed
    assert b"real-time" not in collected
    assert b"answer is 42" in collected
    assert len(client.stream_calls) == 2
    mock_search.assert_awaited_once_with("latest AI news")


@pytest.mark.asyncio
async def test_guarded_stream_uncertainty_injects_context_into_retry(monkeypatch):
    monkeypatch.setattr("pipeline.hallucination_guard.settings.HALLUCINATION_BUFFER_CHARS", 9999)

    uncertain_chunks = [_make_chat_chunk("As of my knowledge cutoff I can't say.", done=True)]
    retry_chunks = [_make_chat_chunk("ok", done=True)]
    client = FakeAsyncClient(stream_responses=[
        FakeStreamResponse(uncertain_chunks),
        FakeStreamResponse(retry_chunks),
    ])
    body = {"messages": [{"role": "user", "content": "who won the election?"}], "stream": True}

    mock_search = AsyncMock(return_value="[1] Election result: X won")
    with patch("pipeline.hallucination_guard.searxng_search", mock_search):
        async for _ in hg.guarded_stream(body, client, "/api/chat"):
            pass

    # Verify retry request had search context injected in system message
    retry_call = client.stream_calls[1]
    retry_messages = retry_call["json"]["messages"]
    system_msg = next(m for m in retry_messages if m["role"] == "system")
    assert "<search_results>" in system_msg["content"]
    assert "Election result: X won" in system_msg["content"]


# ── guarded_non_stream ─────────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_guarded_non_stream_clean_response_passes_through():
    response_data = {
        "model": "qwen3:4b",
        "message": {"role": "assistant", "content": "Paris is the capital of France."},
        "done": True,
    }
    from tests.helpers import FakeHTTPResponse
    client = FakeAsyncClient(post_responses=[FakeHTTPResponse(json_data=response_data)])
    body = {"messages": [{"role": "user", "content": "capital of France?"}], "stream": False}

    data, status = await hg.guarded_non_stream(body, client, "/api/chat")
    assert status == 200
    assert data["message"]["content"] == "Paris is the capital of France."
    assert len(client.post_calls) == 1  # no retry


@pytest.mark.asyncio
async def test_guarded_non_stream_uncertainty_retries():
    uncertain_data = {
        "model": "qwen3:4b",
        "message": {"role": "assistant", "content": "I don't have real-time access to this."},
        "done": True,
    }
    retry_data = {
        "model": "qwen3:4b",
        "message": {"role": "assistant", "content": "Based on search: the answer is here."},
        "done": True,
    }
    from tests.helpers import FakeHTTPResponse
    client = FakeAsyncClient(post_responses=[
        FakeHTTPResponse(json_data=uncertain_data),
        FakeHTTPResponse(json_data=retry_data),
    ])
    body = {"messages": [{"role": "user", "content": "current stock price?"}], "stream": False}

    mock_search = AsyncMock(return_value="[1] Stock price result")
    with patch("pipeline.hallucination_guard.searxng_search", mock_search):
        data, status = await hg.guarded_non_stream(body, client, "/api/chat")

    assert status == 200
    assert "Based on search" in data["message"]["content"]
    assert len(client.post_calls) == 2
    mock_search.assert_awaited_once()


@pytest.mark.asyncio
async def test_guarded_non_stream_upstream_error_passes_through():
    from tests.helpers import FakeHTTPResponse
    client = FakeAsyncClient(post_responses=[FakeHTTPResponse(status_code=500, json_data={"error": "oops"})])
    body = {"messages": [{"role": "user", "content": "q"}], "stream": False}

    data, status = await hg.guarded_non_stream(body, client, "/api/chat")
    assert status == 500
    assert len(client.post_calls) == 1  # no retry on upstream error
