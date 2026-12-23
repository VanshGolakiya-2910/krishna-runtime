"""Hard maths by running a program: when it applies, model fallback, and what the user sees."""
from __future__ import annotations

import json

import pytest
from fastapi.responses import JSONResponse, StreamingResponse

from pipeline import code_solve, tool_client
from pipeline.execution_trace import ExecutionTrace
from tests.test_tool_loop import FakeTools, collect, text_of

GOOD = {"ok": True, "content": "Exit code 0.\n\nstdout:\n1548136\n", "data": {"exit_code": 0}}
BAD = {"ok": False, "content": "Exit code 1\n\nstderr:\nNameError: x", "data": {"exit_code": 1}}
Q = "sum of all prime numbers below 5000"


@pytest.mark.parametrize("q,yes", [
    (Q, True), ("how many ways to arrange 5 books", True), ("probability of two sixes", True), ("and with 12%", True),
    ("why did you pick u = x", False), ("explain what 7 factorial means", False), ("prove that sqrt(2) is irrational", False),
    ("what is a derivative", False), ("show it with the quadratic formula", False), ("how do i calculate gst", False),
])
def test_worth_solving(q, yes):
    assert code_solve.worth_solving(q) is yes


def test_applies_to_math_chat_only():
    b = {"messages": [{"role": "user", "content": Q}]}
    assert code_solve.applies(b, "MATH", "/api/chat")
    assert not code_solve.applies(b, "GENERAL", "/api/chat") and not code_solve.applies(b, "MATH", "/api/generate")


class Writers:
    """Ollama stand-in: one program (or None = HTTP 500) per model."""
    def __init__(self, programs):
        self.programs, self.asked = programs, []

    async def post(self, url, json=None, timeout=None):
        self.asked.append(json)
        code = self.programs[json["model"]]

        class R:
            status_code = 500 if code is None else 200

            def json(self):
                return {"message": {"content": f"```python\n{code}\n```"}}
        return R()


@pytest.fixture
def tools():
    fake = FakeTools()
    results = {"good": GOOD, "bad": BAD, "silent": {"ok": True, "content": "Exit code 0.\n\nstdout: (empty)", "data": {"exit_code": 0}},
               "nosandbox": {"ok": False, "content": "no Docker"}}

    async def execute(name, args, timeout=None):
        fake.calls.append(args["code"])
        return results[args["code"]]
    fake.execute = execute
    tool_client.reset_client(fake)
    yield fake
    tool_client.reset_client(None)


MODELS = [("coder", False), ("thinker", True), ("third", False)]


@pytest.mark.asyncio
@pytest.mark.parametrize("coder,thinker,asked,solved", [
    ("good", "good", ["coder"], True),                       # first model is enough
    ("bad", "good", ["coder", "thinker"], True),             # its program fails → the next model tries
    ("silent", "good", ["coder", "thinker"], True),          # printed nothing
    (None, "good", ["coder", "thinker"], True),              # model error
    ("n = input()", "good", ["coder", "thinker"], True),     # never run a program that waits for input
    ("bad", "bad", ["coder", "thinker"], False),             # two attempts at most
    ("nosandbox", "good", ["coder"], False),                 # no sandbox: another model won't help
])
async def test_escalation(tools, coder, thinker, asked, solved):
    o, tr = Writers({"coder": coder, "thinker": thinker, "third": "good"}), ExecutionTrace()
    out = await code_solve.solve([{"role": "user", "content": Q}], MODELS, o, tr)
    assert [r["model"] for r in o.asked] == asked and (out is not None) is solved
    assert "think" not in o.asked[0] and all(r["think"] is False for r in o.asked if r["model"] == "thinker")
    assert len(tr.tool_calls) == len(tools.calls)


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [True, False])
@pytest.mark.parametrize("program", ["good", "bad"])
async def test_answer_uses_the_result_or_falls_back(tools, stream, program):
    seen = {}

    def reply(name):
        async def f(body):
            seen[name] = body
            data = {"message": {"role": "assistant", "content": name}, "done": True}
            async def it():
                yield json.dumps(data).encode() + b"\n"
            return StreamingResponse(it()) if stream else JSONResponse(data)
        return f

    body = {"model": "m", "stream": stream, "tools": [1], "messages": [{"role": "user", "content": Q}]}
    rsp = await code_solve.respond(body, MODELS[:1], Writers({"coder": program}), None, reply("ANSWER"), reply("NORMAL"))
    text = text_of(await collect(rsp)) if stream else json.loads(rsp.body)["message"]["content"]
    if program == "good":
        assert text.index("```python\ngood") < text.index("1548136") < text.index("ANSWER")
        assert "1548136" in seen["ANSWER"]["messages"][-1]["content"] and "tools" not in seen["ANSWER"]
    else:
        assert text.endswith("NORMAL") and "Worked out" not in text and seen["NORMAL"] is body
