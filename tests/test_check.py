"""Answer checking (check/): conservative verdicts, and never in the way of a reply."""
from __future__ import annotations

import json

import pytest
from fastapi.responses import JSONResponse, StreamingResponse

from check import code, math, runner
from check.result import CheckResult
from config.settings import settings
from pipeline.execution_trace import ExecutionTrace


# ── arithmetic ───────────────────────────────────────────────────────────────

@pytest.mark.parametrize("text", [
    "12 × 7 = 84", "Total = 3 + 4 = 7", "2400 - 360 = 2,040 rupees", "1,385 / 12 = 115.42", "10 / 3 = 3.33",
    "- 5 * 28 = 140\n- 2 * 45 = 90", r"\[ \frac{420}{140} = 3 \]", r"\(80 + 60 = 140\)", "₹40 x 18 = ₹720",
    "15 / 60 * 100 = 25%", "15 / 60 = 25%", "15% * 80 = 12", "100% - 15% = 85%", "2^5 = 32", "**3 + 4 = 7**",
    "3 + 4 = 5 + 2 = 7", "1. 8 * 15 = 120", "10,000 * 1.08 = 10800", "2 ** 3 = 8",
])
def test_correct_steps_pass(text):
    assert math.check(text).status == "passed", math.steps(text)


@pytest.mark.parametrize("text,right", [
    ("12 × 7 = 86", "84"), ("So 3 + 4 = 8 apples", "7"), ("5 * 28 = 140 and 140 + 90 = 220", "230"),
    (r"\frac{420}{140} = 4", "3"), ("2400 * 0.85 = 2140", "2040"), ("10 / 4 = 2.7", "2.5"),
])
def test_wrong_steps_fail_with_the_right_value(text, right):
    r = math.check(text)
    assert r.status == "failed" and r.detail.endswith(right) and right in r.feedback


@pytest.mark.parametrize("text", [
    "The answer is 42.", "2x + 3 = 7", "x + 3 * 4 = 12", "3 + 4 = 7x", "17 / 5 = 3 remainder 2", "17 / 5 = 3 R 2",
    "7 + 8 = 3 (mod 12)", "In binary, 101 + 11 = 1000", "It is wrong to say 2 + 2 = 5", "100 - 20% = 80",
    "5 apples + 3 * 2 = 11", "1200 * 1000 = 1.2 million", "3 + 4 = 7 + x", "2 + 2 = 5?", "```python\nx = 2 + 2 = 5\n```",
    "f(2 + 1 = 5", "48000 * 1.1025 = 52,  920", "9 ** 9 ** 9 = 1", "1 / 0 = 0",
])
def test_ambiguous_steps_are_ignored(text):
    assert math.check(text).status == "skipped", math.steps(text)


@pytest.mark.parametrize("text,value", [
    ("Answer: 2,284.80 rupees", 2284.8), (r"so \boxed{42}", 42), ("The answer is **12.5**.", 12.5),
    ("3 + 4 = 7\nSo there are 7 left.", 7), ("Answer: 3 + 4 = 7", 7), ("**Answer:** -5", -5), ("no idea", None), ("Answer: 53, 000", 53000),
])
def test_final_number(text, value):
    assert math.final_number(text) == value


# ── code ─────────────────────────────────────────────────────────────────────

class Sandbox:
    def __init__(self, exit_code=0, content="Exit code 0.", **data):
        self.result = {"ok": exit_code == 0, "content": content, "data": {"exit_code": exit_code, **data}}
        self.ran = []

    async def execute(self, name, arguments, timeout):
        self.ran.append(arguments["code"])
        return self.result


async def judge(answer, sandbox, question="write it"):
    return await code.check(question, answer, sandbox, 5)


ONE = "```python\nprint(1)\n```"


@pytest.mark.asyncio
async def test_code_that_runs_passes_and_user_asserts_are_the_tests():
    assert (await judge(ONE, Sandbox())).detail == "the code runs without errors"
    box = Sandbox()
    r = await judge(ONE, box, "write f\nassert f(1) == 2")
    assert r.detail == "your tests passed" and "assert f(1) == 2" in box.ran[0]


@pytest.mark.asyncio
@pytest.mark.parametrize("error,status", [
    ("TypeError: can only concatenate str", "failed"), ("  File x\nSyntaxError: invalid syntax", "failed"),
    ("NameError: name 'Counter' is not defined", "failed"), ("NameError: name 'df' is not defined", "skipped"),
    ("ModuleNotFoundError: No module named 'requests'", "skipped"), ("FileNotFoundError: data.csv", "skipped"),
    ("EOFError: EOF when reading a line", "skipped"), ("something odd", "skipped"),
])
async def test_only_the_codes_own_errors_fail(error, status):
    assert (await judge(ONE, Sandbox(1, f"Exit code 1\n\nstderr:\n{error}"))).status == status


@pytest.mark.asyncio
async def test_code_check_skips_what_it_cannot_judge():
    assert (await judge("no code here", Sandbox())).status == "skipped"
    assert (await judge("```js\nlet a\n```", Sandbox())).status == "skipped"
    box = Sandbox()
    assert (await judge("```python\nx = input()\n```", box)).status == "skipped" and not box.ran
    assert (await judge(ONE + "\n" + ONE, Sandbox(1, "ValueError: x"))).status == "skipped"
    down = Sandbox()
    down.result = {"ok": False, "content": "run_python is unavailable right now."}
    assert (await judge(ONE, down)).status == "skipped"


def test_code_without_a_language_or_fence_is_found():
    assert code.python_blocks("def f():\n    return 1") == ["def f():\n    return 1"]
    assert code.python_blocks("Here:\n```\nimport os\n```") == ["import os"]
    assert code.python_blocks("Just words.") == [] and code.python_blocks("```\nls -la\n```") == []


# ── runner ───────────────────────────────────────────────────────────────────

@pytest.fixture
def on(monkeypatch):
    monkeypatch.setattr(settings, "CHECK_ENABLED", True)
    monkeypatch.setattr(settings, "CHECK_LEVEL", "full")


def chunk(text="", **kw):
    return json.dumps({"model": "m", "message": {"role": "assistant", "content": text}, "done": False, **kw}).encode() + b"\n"


END = {"done": True, "eval_count": 5}


async def stream(parts, route="MATH"):
    async def inner():
        for p in parts:
            yield p
    etrace = ExecutionTrace()
    body = {"messages": [{"role": "user", "content": "q"}], "model": "m"}
    r = await runner.apply(StreamingResponse(inner()), body, None, "/api/chat", route, etrace)
    raw = b"".join([c async for c in r.body_iterator])
    return raw, etrace


@pytest.mark.asyncio
async def test_stream_gets_a_footer_before_done(on):
    raw, etrace = await stream([chunk("3 + 4 "), chunk("= 8"), chunk(**END)])
    lines = [json.loads(x) for x in raw.splitlines()]
    assert [x["done"] for x in lines] == [False, False, False, True]
    assert "⚠ 3 + 4 = 8 looks wrong: it's 7" in lines[2]["message"]["content"]
    assert etrace.to_dict()["check"]["status"] == "failed"


@pytest.mark.asyncio
async def test_stream_chunks_split_mid_line(on):
    whole = chunk("3 + 4 = 7") + chunk(**END)
    raw, etrace = await stream([whole[i:i + 7] for i in range(0, len(whole), 7)])
    assert len(raw.splitlines()) == 3 and etrace.check["status"] == "passed"


@pytest.mark.asyncio
async def test_unjudged_and_error_streams_are_unchanged(on):
    for parts in ([chunk("hello"), chunk(**END)], [chunk("failed 1 + 1 = 3", done=True)], [chunk("3 + 4 = 8")]):
        raw, _ = await stream(parts)
        assert raw == b"".join(parts)


@pytest.mark.asyncio
async def test_off_by_default_and_other_routes_are_untouched(on, monkeypatch):
    parts = [chunk("3 + 4 = 8"), chunk(**END)]
    assert (await stream(parts, "GENERAL"))[0] == b"".join(parts)
    monkeypatch.setattr(settings, "CHECK_LEVEL", "cheap")
    assert runner.checker_for("CODING") is None and runner.checker_for("MATH")
    monkeypatch.setattr(settings, "CHECK_ENABLED", False)
    assert (await stream(parts))[0] == b"".join(parts)
    assert type(settings).model_fields["CHECK_ENABLED"].default is False


@pytest.mark.asyncio
async def test_a_crashing_checker_does_not_break_the_reply(on, monkeypatch):
    monkeypatch.setattr(math, "check", lambda a: 1 / 0)
    parts = [chunk("3 + 4 = 8"), chunk(**END)]
    raw, etrace = await stream(parts)
    assert raw == b"".join(parts) and etrace.check["status"] == "skipped"


def reply(text):
    return JSONResponse({"model": "m", "message": {"role": "assistant", "content": text}, "done": True, "eval_count": 5})


async def ask(monkeypatch, first, *more, route="MATH"):
    """Non-streaming request whose regenerations return `more` in order."""
    sent, queue = [], list(more)

    async def forward(body, ollama, endpoint, route="GENERAL"):
        sent.append(body)
        return reply(queue.pop(0))
    monkeypatch.setattr("pipeline.transport.forward", forward)
    etrace = ExecutionTrace()
    body = {"messages": [{"role": "user", "content": "q"}], "model": "m", "options": {"temperature": 0.0}}
    r = await runner.apply(reply(first), body, None, "/api/chat", route, etrace)
    assert len(body["messages"]) == 1                        # the request itself isn't modified
    return json.loads(r.body)["message"]["content"], sent, etrace.check


@pytest.mark.asyncio
async def test_no_extra_generations_unless_enabled(on, monkeypatch):
    text, sent, check = await ask(monkeypatch, "3 + 4 = 8")
    assert not sent and "⚠" in text and check["status"] == "failed"


@pytest.mark.asyncio
async def test_retry_uses_feedback_and_keeps_the_fixed_answer(on, monkeypatch):
    monkeypatch.setattr(settings, "CHECK_MAX_RETRIES", 2)
    text, sent, check = await ask(monkeypatch, "3 + 4 = 8", "3 + 4 = 7")
    assert text.startswith("3 + 4 = 7") and "✓" in text and len(sent) == 1
    assert "correct value is 7" in sent[0]["messages"][-1]["content"]
    assert check["extra_generations"] == 1


@pytest.mark.asyncio
async def test_retries_are_capped_and_fall_back_to_the_first_answer(on, monkeypatch):
    monkeypatch.setattr(settings, "CHECK_MAX_RETRIES", 2)
    text, sent, _ = await ask(monkeypatch, "3 + 4 = 8", "3 + 4 = 9", "3 + 4 = 6", "never")
    assert text.startswith("3 + 4 = 8") and "⚠" in text and len(sent) == 2


@pytest.mark.asyncio
async def test_voting_stops_when_two_agree(on, monkeypatch):
    monkeypatch.setattr(settings, "CHECK_VOTE_SAMPLES", 3)
    _, sent, _ = await ask(monkeypatch, "Answer: 5", "Answer: 5", "never")
    assert len(sent) == 1 and sent[0]["options"]["temperature"] == runner.VOTE_TEMPERATURE
    text, sent, _ = await ask(monkeypatch, "Answer: 5", "Answer: 6", "Answer: 6")
    assert text.startswith("Answer: 6") and len(sent) == 2
    text, _, _ = await ask(monkeypatch, "Answer: 5", "Answer: 6", "Answer: 7")
    assert text.startswith("Answer: 5")


def test_our_footers_are_removed_from_history():
    note = runner.footer(CheckResult("failed", "arithmetic", "3 * 4 = 13 looks wrong: it's 12"))
    body = {"messages": [{"role": "assistant", "content": "hi" + note},
                         {"role": "assistant", "content": "a\n\n---\n*my own note*"}]}
    runner.strip_footers(body)
    assert [m["content"] for m in body["messages"]] == ["hi", "a\n\n---\n*my own note*"]
