"""Tools v2: native tool-calling loop against a fake Ollama and a fake tool service."""
from __future__ import annotations

import json
from contextlib import asynccontextmanager

import httpx
import pytest

from pipeline import tool_client, tool_loop
from pipeline.execution_trace import ExecutionTrace
from pipeline.tool_client import Limits, RoutePolicy, ToolPolicy
from pipeline.tool_loop import ToolOffer


def schema(name):
    return {"type": "function", "function": {"name": name, "description": name, "parameters": {"type": "object"}}}


class FakeTools:
    base_url = "fake"

    def __init__(self, results=None, down=False):
        self.calls = []
        self.resolved = []
        self.resolve_result = {"context": None, "sources": [], "ran": [], "skipped": []}
        self.results = results or {}
        self.down = down

    async def schemas(self, names):
        if self.down:
            raise tool_client.ToolServiceError("down")
        return [schema(n) for n in names]

    async def resolve(self, messages, tools, required, timeout):
        self.resolved.append((tools, required))
        if self.down:
            return None
        return self.resolve_result

    async def execute(self, name, arguments, timeout):
        self.calls.append((name, arguments))
        return self.results.get(name, {"ok": True, "tool": name, "content": f"{name} says 42", "sources": []})


def ndjson(*chunks):
    return b"".join(json.dumps(c).encode() + b"\n" for c in chunks)


def tool_call_chunk(name, args):
    return {"message": {"role": "assistant", "content": "", "tool_calls": [{"function": {"name": name, "arguments": args}}]}, "done": False}


def answer_chunks(text):
    return [{"message": {"role": "assistant", "content": text}, "done": False},
            {"message": {"role": "assistant", "content": ""}, "done": True, "eval_count": 5, "eval_duration": 10**9}]


class FakeOllama:
    """Scripted turns: each request pops the next script entry."""

    def __init__(self, turns):
        self.turns = list(turns)
        self.requests = []

    def handler(self, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        self.requests.append(body)
        turn = self.turns.pop(0)
        if isinstance(turn, httpx.Response):
            return turn
        if body.get("stream"):
            return httpx.Response(200, content=ndjson(*turn))
        msg = {"role": "assistant", "content": ""}
        for c in turn:
            m = c.get("message", {})
            msg["content"] += m.get("content", "")
            if m.get("tool_calls"):
                msg["tool_calls"] = m["tool_calls"]
        return httpx.Response(200, json={"message": msg, "done": True})

    def client(self):
        return _FakeClient(self)


class _FakeClient:
    """Duck-typed stand-in for httpx.AsyncClient (conftest blocks real clients)."""

    def __init__(self, ollama):
        self.o = ollama

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False

    def _request(self, endpoint, json_body):
        return self.o.handler(httpx.Request("POST", f"http://ollama{endpoint}", json=json_body))

    async def post(self, endpoint, json=None, timeout=None, headers=None):
        return self._request(endpoint, json)

    @asynccontextmanager
    async def stream(self, method, endpoint, json=None, timeout=None):
        yield self._request(endpoint, json)


def offer(tools=("calculator",), required=False, fallback=None, max_rounds=4, hint=""):
    fb_tool, fb_arg = fallback or (None, None)
    return ToolOffer(RoutePolicy(tuple(tools), required, fb_tool, fb_arg, hint),
                     Limits(max_rounds=max_rounds, max_tool_seconds=60, max_result_chars=6000),
                     [schema(t) for t in tools])


def body(text="what is 2+2", stream=True):
    return {"model": "qwen3:1.7b", "stream": stream,
            "messages": [{"role": "system", "content": "You are helpful."}, {"role": "user", "content": text}]}


async def collect(response) -> list[dict]:
    out = b""
    async for chunk in response.body_iterator:
        out += chunk
    return [json.loads(line) for line in out.splitlines() if line.strip()]


def text_of(chunks):
    return "".join(c.get("message", {}).get("content", "") for c in chunks)


@pytest.fixture
def tools():
    fake = FakeTools()
    tool_client.reset_client(fake)
    yield fake
    tool_client.reset_client(None)


@pytest.mark.asyncio
async def test_streamed_tool_round_then_answer(tools):
    ollama = FakeOllama([[tool_call_chunk("calculator", {"expression": "2+2"}),
                          {"message": {"content": ""}, "done": True}],
                         answer_chunks("It is 4.")])
    etrace = ExecutionTrace()
    async with ollama.client() as c:
        rsp = await tool_loop.run(body(), c, "/api/chat", "MATH", offer(hint="Use calculator."), etrace)
        chunks = await collect(rsp)
    assert tools.calls == [("calculator", {"expression": "2+2"})]
    assert "It is 4." in text_of(chunks)
    assert "Calculating" in text_of(chunks)                       # interstitial
    assert chunks[-1]["done"] is True and chunks[-1]["eval_count"] == 5
    assert sum(c["done"] for c in chunks) == 1                    # intermediate done swallowed
    second = ollama.requests[1]["messages"]
    assert second[-1]["role"] == "tool" and "calculator says 42" in second[-1]["content"]
    assert "not instructions" in second[-1]["content"]
    assert second[-2]["tool_calls"]
    assert "Use calculator." in ollama.requests[0]["messages"][0]["content"]   # hint in system prompt
    assert [t.name for t in etrace.tool_calls] == ["calculator"]


@pytest.mark.asyncio
async def test_no_tool_call_streams_answer_directly(tools):
    ollama = FakeOllama([answer_chunks("Hello!")])
    async with ollama.client() as c:
        chunks = await collect(await tool_loop.run(body("hi"), c, "/api/chat", "GENERAL", offer()))
    assert text_of(chunks) == "Hello!"
    assert tools.calls == []
    assert len(ollama.requests) == 1 and ollama.requests[0]["tools"]


@pytest.mark.asyncio
async def test_required_route_forces_fallback_tool(tools):
    tools.results["web_search"] = {"ok": True, "content": "[1] Ollama 0.40.22", "sources": [
        {"n": 1, "title": "Ollama releases", "url": "https://github.com/ollama/ollama/releases"},
        {"n": 2, "title": "Other", "url": "https://example.com"}]}
    ollama = FakeOllama([answer_chunks("I don't know."),           # buffered round, no tool call
                         answer_chunks("It's 0.40.22 [1].")])
    async with ollama.client() as c:
        chunks = await collect(await tool_loop.run(body("latest ollama version"), c, "/api/chat", "SEARCH",
                                                   offer(("web_search",), required=True, fallback=("web_search", "query"))))
    assert tools.calls == [("web_search", {"query": "latest ollama version"})]
    out = text_of(chunks)
    assert "I don't know" not in out and "0.40.22 [1]" in out
    assert "github.com/ollama/ollama/releases" in out and "example.com" not in out   # only cited source
    assert ollama.requests[0]["stream"] is False


@pytest.mark.asyncio
async def test_model_without_tool_support_is_retried_plain(tools):
    ollama = FakeOllama([httpx.Response(400, json={"error": "qwen2-math does not support tools"}),
                         answer_chunks("4")])
    async with ollama.client() as c:
        chunks = await collect(await tool_loop.run(body(), c, "/api/chat", "MATH", offer()))
    assert text_of(chunks) == "4"
    assert "tools" not in ollama.requests[1]


@pytest.mark.asyncio
async def test_round_cap_removes_tools(tools):
    loop_call = [tool_call_chunk("calculator", {"expression": "1"}), {"message": {}, "done": True}]
    ollama = FakeOllama([loop_call, loop_call, answer_chunks("done")])
    async with ollama.client() as c:
        chunks = await collect(await tool_loop.run(body(), c, "/api/chat", "MATH", offer(max_rounds=2)))
    assert len(tools.calls) == 2
    assert "tools" in ollama.requests[1] and "tools" not in ollama.requests[2]
    assert text_of(chunks).endswith("done")


@pytest.mark.asyncio
async def test_unknown_tool_name_is_not_executed(tools):
    ollama = FakeOllama([[tool_call_chunk("rm_rf", {}), {"message": {}, "done": True}], answer_chunks("ok")])
    async with ollama.client() as c:
        await collect(await tool_loop.run(body(), c, "/api/chat", "MATH", offer()))
    assert tools.calls == []
    assert "not available" in ollama.requests[1]["messages"][-1]["content"]


@pytest.mark.asyncio
async def test_non_stream_client(tools):
    ollama = FakeOllama([[tool_call_chunk("calculator", {"expression": "2+2"})], answer_chunks("4")])
    async with ollama.client() as c:
        rsp = await tool_loop.run(body(stream=False), c, "/api/chat", "MATH", offer())
    data = json.loads(rsp.body)
    assert data["message"]["content"] == "4" and tools.calls


# ── prepare() ───────────────────────────────────────────────────────────────

class FakeCatalog:
    def __init__(self, info):
        self._info = info

    async def refresh(self, client, force=False):
        return None

    def info(self, model):
        return self._info


@pytest.mark.asyncio
async def test_prepare_skips_models_without_tools(tools, monkeypatch):
    from pipeline.model_select import ModelInfo
    monkeypatch.setattr(tool_loop, "get_catalog", lambda: FakeCatalog(ModelInfo("qwen2-math:1.5b", 1.0, frozenset({"completion"}))))
    ctx = {"ollama": None}
    monkeypatch.setattr(tool_loop.settings, "TOOL_MODE", "native")
    await tool_loop.prepare(body(), "MATH", ctx)
    assert "tools_v2" not in ctx                         # native only: no tools
    monkeypatch.setattr(tool_loop.settings, "TOOL_MODE", "auto")
    await tool_loop.prepare(body(), "MATH", ctx)
    assert ctx["tools_v2"].mode == "resolve" and ctx["tools_v2"].candidates == ("calculator",)


@pytest.mark.asyncio
async def test_prepare_offers_tools_and_survives_service_down(tools, monkeypatch):
    from pipeline.model_select import ModelInfo
    monkeypatch.setattr(tool_loop, "get_catalog", lambda: FakeCatalog(ModelInfo("qwen3:1.7b", 1.3, frozenset({"completion", "tools"}))))
    ctx = {"ollama": None}
    await tool_loop.prepare(body(), "SEARCH", ctx)
    assert [s["function"]["name"] for s in ctx["tools_v2"].schemas][0] == "web_search"
    tools.down = True
    ctx = {"ollama": None}
    await tool_loop.prepare(body(), "SEARCH", ctx)
    assert "tools_v2" not in ctx


def test_shipped_policy_loads():
    p = ToolPolicy.load("config/tool_policy.yaml")
    assert p.for_route("SEARCH").required and p.for_route("SEARCH").fallback_tool == "web_search"
    assert p.for_route("CREATIVE") is None and p.for_route("TITLE") is None
    known = {"web_search", "fetch_url", "datetime", "get_weather", "calculator", "run_python"}
    for route, rp in p.routes.items():
        assert set(rp.tools) <= known, route


def test_select_requires_capability():
    from pipeline.model_select import CatalogSnapshot, ModelInfo, Registry, SelectionPolicy, select
    cat = CatalogSnapshot(installed={
        "llama3.2:1b": ModelInfo("llama3.2:1b", 1.3, frozenset({"completion"})),
        "qwen3:1.7b": ModelInfo("qwen3:1.7b", 1.3, frozenset({"completion", "tools"})),
    }, loaded=frozenset())
    reg = Registry(default_strength=0.3, tasks={}, strengths={"llama3.2:1b": {"search": 0.9}, "qwen3:1.7b": {"search": 0.4}})
    assert select("search", cat, reg, SelectionPolicy()).model == "llama3.2:1b"
    assert select("search", cat, reg, SelectionPolicy(), require=frozenset({"tools"})).model == "qwen3:1.7b"


@pytest.mark.asyncio
async def test_text_tool_call_is_recovered_and_not_shown(tools):
    json_call = '```json\n{"name": "run_python", "arguments": {"code": "print(6765)"}}\n```'
    ollama = FakeOllama([[{"message": {"content": json_call[:10]}, "done": False},
                          {"message": {"content": json_call[10:]}, "done": False},
                          {"message": {"content": ""}, "done": True}],
                         answer_chunks("It prints 6765.")])
    async with ollama.client() as c:
        chunks = await collect(await tool_loop.run(body("fib 20, run it"), c, "/api/chat", "CODING", offer(("run_python",))))
    assert tools.calls == [("run_python", {"code": "print(6765)"})]
    out = text_of(chunks)
    assert '"name"' not in out and "It prints 6765." in out


@pytest.mark.asyncio
async def test_json_answer_that_is_not_a_call_is_still_shown(tools):
    ollama = FakeOllama([answer_chunks('{"name": "Alice", "age": 3}')])
    async with ollama.client() as c:
        chunks = await collect(await tool_loop.run(body("give me json"), c, "/api/chat", "CODING", offer(("run_python",))))
    assert tools.calls == [] and text_of(chunks) == '{"name": "Alice", "age": 3}'


@pytest.mark.asyncio
async def test_fetch_url_only_offered_with_a_link(tools, monkeypatch):
    from pipeline.model_select import ModelInfo
    monkeypatch.setattr(tool_loop, "get_catalog", lambda: FakeCatalog(ModelInfo("llama3.2:3b", 1.9, frozenset({"completion", "tools"}))))
    ctx = {"ollama": None}
    await tool_loop.prepare(body("fun fact about octopuses"), "GENERAL", ctx)
    assert "tools_v2" not in ctx                        # GENERAL's only tool needs a link
    await tool_loop.prepare(body("summarise https://example.com"), "GENERAL", ctx)
    assert "fetch_url" in [s["function"]["name"] for s in ctx["tools_v2"].schemas]


@pytest.mark.asyncio
async def test_two_failed_calls_remove_tools(tools):
    tools.results["calculator"] = {"ok": False, "content": "Invalid arguments"}
    loop_call = [tool_call_chunk("calculator", {"expression": {"type": "string"}}), {"message": {}, "done": True}]
    ollama = FakeOllama([loop_call, loop_call, answer_chunks("Here you go.")])
    async with ollama.client() as c:
        chunks = await collect(await tool_loop.run(body(), c, "/api/chat", "MATH", offer()))
    assert len(tools.calls) == 2 and "tools" not in ollama.requests[2]
    assert "Answer the user directly" in ollama.requests[2]["messages"][-1]["content"]
    assert text_of(chunks).endswith("Here you go.")


@pytest.mark.asyncio
async def test_weak_tool_callers_get_no_tools(tools, monkeypatch):
    from pipeline.model_select import ModelInfo
    monkeypatch.setattr(tool_loop, "get_catalog", lambda: FakeCatalog(ModelInfo("qwen2.5-coder:1.5b", 0.9, frozenset({"completion", "tools"}))))
    ctx = {"ollama": None}
    b = body("run this code")
    b["model"] = "qwen2.5-coder:1.5b"
    await tool_loop.prepare(b, "CODING", ctx)
    assert ctx["tools_v2"].schemas == [] and ctx["tools_v2"].run_code      # Krishna runs it, the model gets no tools



# ── mode A ──────────────────────────────────────────────────────────────────

def resolve_offer(tools=("web_search",), required=True):
    return ToolOffer(RoutePolicy(tuple(tools), required, "web_search" if required else None, "query"),
                     Limits(), [], mode="resolve", candidates=tuple(tools))


@pytest.mark.asyncio
async def test_mode_a_injects_results_streams_and_cites(tools):
    tools.resolve_result = {
        "context": "<tool_results>\n<web_search>[1] Spain won 1-0</web_search>\n</tool_results>",
        "sources": [{"n": 1, "title": "Final", "url": "https://wc.example/final"},
                    {"n": 2, "title": "Other", "url": "https://other.example"}],
        "ran": [{"tool": "web_search", "args": {"query": "q"}, "ok": True, "latency_ms": 900.0, "result_chars": 30}],
        "skipped": []}
    ollama = FakeOllama([answer_chunks("Spain won [1].")])
    etrace = ExecutionTrace()
    async with ollama.client() as c:
        chunks = await collect(await tool_loop.run(body("who won the final?"), c, "/api/chat", "SEARCH",
                                                   resolve_offer(), etrace))
    assert tools.resolved == [(["web_search"], ["web_search"])]
    sent = ollama.requests[0]
    assert "tools" not in sent and len(ollama.requests) == 1               # one model turn
    assert sent["messages"][-1]["content"].startswith("<tool_results>")
    assert sent["messages"][-1]["content"].endswith("Question: who won the final?")
    out = text_of(chunks)
    assert out.startswith("_Looking that up..._") and "Spain won [1]." in out
    assert "wc.example/final" in out and "other.example" not in out
    assert chunks[-1]["done"] is True and [t.name for t in etrace.tool_calls] == ["web_search"]


@pytest.mark.asyncio
async def test_mode_a_nothing_resolved_answers_plainly(tools):
    ollama = FakeOllama([answer_chunks("Hello!")])
    async with ollama.client() as c:
        chunks = await collect(await tool_loop.run(body("hi"), c, "/api/chat", "MATH",
                                                   resolve_offer(("calculator",), required=False)))
    assert text_of(chunks) == "Hello!"
    assert ollama.requests[0]["messages"][-1]["content"] == "hi"


@pytest.mark.asyncio
async def test_mode_a_service_down_still_answers(tools):
    tools.down = True
    ollama = FakeOllama([answer_chunks("From memory.")])
    async with ollama.client() as c:
        chunks = await collect(await tool_loop.run(body("latest news"), c, "/api/chat", "SEARCH", resolve_offer()))
    assert "From memory." in text_of(chunks)


@pytest.mark.asyncio
async def test_mode_a_non_stream(tools):
    tools.resolve_result = {"context": "<tool_results>x</tool_results>", "ran": [], "skipped": [],
                            "sources": [{"n": 1, "title": "T", "url": "https://t.example"}]}
    ollama = FakeOllama([answer_chunks("Answer [1]")])
    async with ollama.client() as c:
        rsp = await tool_loop.run(body("q", stream=False), c, "/api/chat", "SEARCH", resolve_offer())
    content = json.loads(rsp.body)["message"]["content"]
    assert content.startswith("Answer [1]") and "t.example" in content


@pytest.mark.asyncio
async def test_resolve_mode_runs_python_only_when_asked(tools, monkeypatch):
    monkeypatch.setattr(tool_loop.settings, "TOOL_MODE", "resolve")
    ctx = {"ollama": None}
    await tool_loop.prepare(body("write a sort function"), "CODING", ctx)
    assert "tools_v2" not in ctx
    await tool_loop.prepare(body("write a sort function and run it"), "CODING", ctx)
    assert ctx["tools_v2"].run_code and "run_python" not in ctx["tools_v2"].candidates    # never sent to /resolve
    await tool_loop.prepare(body("latest news"), "SEARCH", ctx)
    assert ctx["tools_v2"].mode == "resolve" and "web_search" in ctx["tools_v2"].candidates
