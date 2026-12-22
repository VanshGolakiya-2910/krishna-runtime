"""MCP endpoint over the real ASGI app (JSON-RPC, stateless Streamable HTTP)."""
from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from tool_service import app as app_module
from tool_service.config import settings

HEADERS = {"Content-Type": "application/json", "Accept": "application/json, text/event-stream"}


@pytest.fixture(scope="module")
def client():
    # The session manager's run() may only be entered once per process — one client for all tests.
    with TestClient(app_module.app, base_url="http://127.0.0.1:11436") as c:
        yield c


def rpc(client, method, params=None, headers=None, id_=1):
    body = {"jsonrpc": "2.0", "id": id_, "method": method}
    if params is not None:
        body["params"] = params
    return client.post("/mcp", json=body, headers={**HEADERS, **(headers or {})})


def test_initialize(client):
    r = rpc(client, "initialize", {"protocolVersion": "2025-06-18", "capabilities": {},
                                   "clientInfo": {"name": "test", "version": "0"}})
    assert r.status_code == 200
    res = r.json()["result"]
    assert res["serverInfo"]["name"] == "krishna-tools"
    assert "tools" in res["capabilities"]


def test_tools_list_matches_http_tools(client):
    mcp_tools = {t["name"]: t for t in rpc(client, "tools/list").json()["result"]["tools"]}
    http_tools = {t["function"]["name"]: t["function"] for t in client.get("/tools").json()["tools"]}
    assert set(mcp_tools) == set(http_tools)
    for name, t in mcp_tools.items():
        assert t["inputSchema"] == http_tools[name]["parameters"]
        assert t["annotations"]["destructiveHint"] is False


def test_call_ok_returns_text_and_structured(client):
    r = rpc(client, "tools/call", {"name": "calculator", "arguments": {"expression": "6*7"}})
    res = r.json()["result"]
    assert res["isError"] is False
    assert "42" in res["content"][0]["text"]
    assert res["structuredContent"]["ok"] is True and res["structuredContent"]["tool"] == "calculator"


@pytest.mark.parametrize("name,args,needle", [
    ("calculator", {"nope": 1}, "expression"),
    ("fetch_url", {"url": "http://127.0.0.1:11434/api/tags"}, "private"),
    ("no_such_tool", {}, "Unknown tool"),
])
def test_call_failures_are_mcp_errors(client, name, args, needle):
    res = rpc(client, "tools/call", {"name": name, "arguments": args}).json()["result"]
    assert res["isError"] is True and needle in res["content"][0]["text"]


def test_dns_rebinding_rejected(client):
    r = rpc(client, "tools/list", headers={"Host": "evil.example"})
    assert r.status_code == 421


def test_bearer_auth_applies_to_mcp(client, monkeypatch):
    monkeypatch.setattr(settings, "AUTH_TOKEN", "s3cret")
    assert rpc(client, "tools/list").status_code == 401
    assert rpc(client, "tools/list", headers={"Authorization": "Bearer wrong"}).status_code == 401
    assert rpc(client, "tools/list", headers={"Authorization": "Bearer s3cret"}).status_code == 200
    assert client.get("/health").status_code == 200          # health stays open
