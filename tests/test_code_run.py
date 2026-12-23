"""Running Python on request in mode A: when it runs, which code, and what the user sees."""
from __future__ import annotations

import json

import pytest

from pipeline import code_run, tool_client, tool_loop
from tests.test_tool_loop import FakeOllama, FakeTools, answer_chunks, body, collect, resolve_offer, text_of

PY = "```python\nprint(6 * 7)\n```"
OK = {"ok": True, "content": "Exit code 0.\n\nstdout:\n42\n", "data": {"exit_code": 0, "timed_out": False}}


@pytest.mark.parametrize("text", [
    "run it", "run it again", "Run this code", "ok run it", "please run the script", "can you run it?", "execute this",
    "run: print(1)", "run this:\nprint(1)", "write a prime sieve and run it", "write a sort program then run it",
    "fix the error and run it", "what is the output of this", "what does this code print?", "show me the output",
    "write fibonacci code and show the output", "i want you to run it", "run",
])
def test_asks_to_run(text):
    assert code_run.asks_to_run(text)


@pytest.mark.parametrize("text", [
    "how do i run it", "how to run this code", "where do i run this", "it crashes when i run it", "don't run it",
    "write a script to run it every hour", "why can't i run this script", "error when i run the code",
    "write code for snake game", "what does this code do", "before you run it explain it", "run a marathon plan",
    "write a cron job that runs a backup", "should i run it on windows", "i run this every day and it is slow",
    "```python\n# run it\nprint(1)\n```\nexplain this",
])
def test_does_not_ask_to_run(text):
    assert not code_run.asks_to_run(text)


def chat(*turns):
    return [{"role": "user" if i % 2 == 0 else "assistant", "content": t} for i, t in enumerate(turns)]


@pytest.mark.parametrize("messages,code,other", [
    (chat("write it", f"Here:\n{PY}", "run it"), "print(6 * 7)", False),
    (chat(f"what does this print?\n{PY}"), "print(6 * 7)", False),
    (chat("run this: print(1 + 1)"), "print(1 + 1)", False),
    (chat("run this\nfor i in range(3):\n    print(i)"), "for i in range(3):\n    print(i)", False),
    (chat("x", PY, "run this:\n```python\nprint(9)\n```"), "print(9)", False),        # their code beats the earlier reply
    (chat("x", PY, "write a prime sieve and run it"), None, False),                   # new code: run the answer
    (chat("x", "```js\nconsole.log(1)\n```", "run it"), None, True),
    (chat("x", "no code here", "run it"), None, False),
    (chat("run hello"), None, False),
])
def test_find_code(messages, code, other):
    assert code_run.find_code(messages) == (code, other)


def test_render_shows_the_sandbox_output_and_errors():
    assert "```text\n42\n```" in code_run.render(OK)
    err = code_run.render({"ok": False, "data": {"exit_code": 1},
                           "content": "Exit code 1\n\nstderr:\nModuleNotFoundError: No module named 'pygame'"})
    assert "didn't finish" in err and "`pygame` isn't in the sandbox" in err
    assert "couldn't run" in code_run.render({"ok": False, "content": "service down"})
    assert "printed nothing" in code_run.render({"ok": True, "data": {"exit_code": 0}, "content": "Exit code 0.\n\nstdout: (empty)"})
    assert code_run.render({**OK, "content": "Exit code 0.\n\nstdout:\n```\nx"}).count("```") == 2     # can't break out


@pytest.fixture
def tools():
    fake = FakeTools(results={"run_python": OK})
    tool_client.reset_client(fake)
    yield fake
    tool_client.reset_client(None)


def run_offer():
    o = resolve_offer((), required=False)
    o.run_code = True
    return o


def request(messages, stream=True):
    return {**body(stream=stream), "messages": messages}


@pytest.mark.asyncio
async def test_run_it_runs_the_previous_answer(tools):
    ollama = FakeOllama([answer_chunks("It multiplies 6 by 7.")])
    async with ollama.client() as c:
        text = text_of(await collect(await tool_loop.run(request(chat("write it", PY, "run it")), c, "/api/chat", "CODING", run_offer())))
    assert tools.calls == [("run_python", {"code": "print(6 * 7)"})]
    assert text.index("42") < text.index("It multiplies")
    assert "real result" in ollama.requests[0]["messages"][-1]["content"] and tools.resolved == []


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [True, False])
async def test_write_and_run_runs_the_new_answer(tools, stream):
    ollama = FakeOllama([answer_chunks(f"Here:\n{PY}")])
    async with ollama.client() as c:
        rsp = await tool_loop.run(request(chat("write 6*7 and run it"), stream), c, "/api/chat", "CODING", run_offer())
        text = text_of(await collect(rsp)) if stream else json.loads(rsp.body)["message"]["content"]
    assert tools.calls == [("run_python", {"code": "print(6 * 7)"})]
    assert text.rstrip().endswith("```text\n42\n```")


@pytest.mark.asyncio
async def test_code_that_waits_for_input_is_not_run(tools):
    ollama = FakeOllama([answer_chunks("ok")])
    async with ollama.client() as c:
        text = text_of(await collect(await tool_loop.run(
            request(chat("x", "```python\nn = input()\n```", "run it")), c, "/api/chat", "CODING", run_offer())))
    assert tools.calls == [] and "waits for typed input" in text
