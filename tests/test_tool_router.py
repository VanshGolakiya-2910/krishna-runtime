from copy import deepcopy

import pytest

from router.tool_router import select_tools
from tools.registry import ToolRegistry
from config.settings import settings


def _schema(name: str) -> dict:
    return ToolRegistry.get(name).to_ollama_schema()


@pytest.fixture(autouse=True)
def enable_tools(monkeypatch):
    monkeypatch.setattr(settings, "TOOLS_ENABLED", True)


def test_select_tools_strips_client_tools_even_when_no_backend_tools_apply():
    body = {"tools": [{"name": "user-tool"}], "tool_choice": "required", "messages": []}

    routed = select_tools(body, "CODING", "HIGH")

    assert "tools" not in routed
    assert "tool_choice" not in routed


def test_select_tools_injects_search_tools_for_high_confidence():
    body = {"messages": []}

    routed = select_tools(body, "SEARCH", "HIGH")

    assert routed["tools"] == [_schema("web_search")]
    assert routed["tool_choice"] == "auto"


def test_select_tools_injects_search_tools_for_medium_confidence():
    body = {"messages": []}

    routed = select_tools(body, "SEARCH", "MEDIUM")

    assert routed["tools"] == [_schema("web_search")]
    assert routed["tool_choice"] == "auto"


def test_select_tools_blocks_weather_tools_for_medium_confidence():
    body = {"messages": []}

    routed = select_tools(body, "WEATHER", "MEDIUM")

    assert "tools" not in routed
    assert "tool_choice" not in routed


def test_select_tools_injects_weather_tools_for_lock_confidence():
    body = {"messages": []}

    routed = select_tools(body, "WEATHER", "LOCK")

    assert routed["tools"] == [_schema("get_weather")]
    assert routed["tool_choice"] == "auto"


def test_select_tools_preserves_unrelated_body_fields():
    original = {"messages": [{"role": "user", "content": "hi"}], "stream": True, "model": "abc"}

    routed = select_tools(deepcopy(original), "SEARCH", "HIGH")

    assert routed["messages"] == original["messages"]
    assert routed["stream"] is True
    assert routed["model"] == "abc"
    assert routed["tools"] == [_schema("web_search")]


def test_select_tools_general_has_no_tools():
    body = {"messages": []}

    routed = select_tools(body, "GENERAL", "HIGH")

    assert "tools" not in routed
    assert "tool_choice" not in routed

