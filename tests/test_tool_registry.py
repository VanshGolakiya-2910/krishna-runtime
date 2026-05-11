"""Tests for tools/registry.py — ToolDefinition, ToolRegistry, @tool decorator."""
from __future__ import annotations

from tools.registry import ToolDefinition, ToolRegistry, tool


async def _noop(**kwargs):
    return "ok"


class TestToolDefinition:
    def test_to_ollama_schema(self):
        defn = ToolDefinition(
            name="test_tool",
            description="A test tool",
            parameters={"type": "object", "properties": {"q": {"type": "string"}}, "required": ["q"]},
            handler=_noop,
        )
        schema = defn.to_ollama_schema()
        assert schema["type"] == "function"
        assert schema["function"]["name"] == "test_tool"
        assert schema["function"]["description"] == "A test tool"
        assert schema["function"]["parameters"]["required"] == ["q"]

    def test_defaults(self):
        defn = ToolDefinition(name="x", description="x", parameters={}, handler=_noop)
        assert defn.cacheable is False
        assert defn.cache_ttl == 300
        assert defn.retryable is True
        assert defn.max_retries == 1
        assert defn.timeout == 10.0

    def test_frozen(self):
        defn = ToolDefinition(name="x", description="x", parameters={}, handler=_noop)
        try:
            defn.name = "y"
            assert False, "should be frozen"
        except AttributeError:
            pass


class TestToolRegistry:
    def test_builtin_tools_registered(self):
        assert ToolRegistry.get("web_search") is not None
        assert ToolRegistry.get("get_weather") is not None

    def test_get_returns_none_for_unknown(self):
        assert ToolRegistry.get("nonexistent_tool_xyz") is None

    def test_all_returns_dict(self):
        all_tools = ToolRegistry.all()
        assert isinstance(all_tools, dict)
        assert "web_search" in all_tools
        assert "get_weather" in all_tools

    def test_schemas_for_route(self):
        schemas = ToolRegistry.schemas_for_route(["web_search", "get_weather"])
        assert len(schemas) == 2
        names = [s["function"]["name"] for s in schemas]
        assert "web_search" in names
        assert "get_weather" in names

    def test_schemas_for_route_skips_unknown(self):
        schemas = ToolRegistry.schemas_for_route(["web_search", "does_not_exist"])
        assert len(schemas) == 1
        assert schemas[0]["function"]["name"] == "web_search"

    def test_schemas_for_route_empty(self):
        assert ToolRegistry.schemas_for_route([]) == []

    def test_register_overwrites(self):
        old = ToolRegistry.get("web_search")
        new_defn = ToolDefinition(
            name="web_search", description="overwritten", parameters={}, handler=_noop,
        )
        ToolRegistry.register(new_defn)
        assert ToolRegistry.get("web_search").description == "overwritten"
        ToolRegistry.register(old)


class TestToolDecorator:
    def test_decorator_registers_and_returns_function(self):
        @tool(name="_test_decorator_tool", description="test", parameters={})
        async def my_handler(q: str) -> str:
            return q

        defn = ToolRegistry.get("_test_decorator_tool")
        assert defn is not None
        assert defn.handler is my_handler
        assert defn.description == "test"

        del ToolRegistry._tools["_test_decorator_tool"]

    def test_decorator_with_options(self):
        @tool(
            name="_test_opts_tool", description="d", parameters={},
            cacheable=True, cache_ttl=999, retryable=False, max_retries=5, timeout=42.0,
        )
        async def handler() -> str:
            return ""

        defn = ToolRegistry.get("_test_opts_tool")
        assert defn.cacheable is True
        assert defn.cache_ttl == 999
        assert defn.retryable is False
        assert defn.max_retries == 5
        assert defn.timeout == 42.0

        del ToolRegistry._tools["_test_opts_tool"]
