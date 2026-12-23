"""Connect the checkers to inference.

A pipeline stage after InferenceStage would never run (the pipeline returns on the first
Response), so InferenceStage passes its response through apply():

  streaming      text goes straight through; only the final `done` chunk waits for the check,
                 and a footer is sent before it. Nothing already shown is ever taken back.
  non-streaming  the finished answer is checked, and may be retried (CHECK_MAX_RETRIES) or
                 voted on (CHECK_VOTE_SAMPLES) before it is returned.

Checking never breaks a reply: any error or timeout becomes `skipped`.
"""
from __future__ import annotations

import asyncio
import copy
import json
import logging
import re
import time

from fastapi.responses import JSONResponse, StreamingResponse

from check import code, math
from check.result import CheckResult, skipped
from config.settings import settings
from pipeline.execution_trace import ExecutionTrace
from pipeline.fallback import get_next_fallback
from pipeline.helpers import get_last_user_text
from pipeline.tool_client import get_client

log = logging.getLogger("krishna.check")

_FOOTER = re.compile(r"\n+---\n\*(?:✓|⚠) [^\n]*\*\s*$")
VOTE_TEMPERATURE = 0.7                  # MATH runs at 0.0, where every sample would be the same


def checker_for(route: str) -> str | None:
    if not settings.CHECK_ENABLED:
        return None
    if route in ("MATH", "REASONING"):
        return math.NAME
    if route == "CODING" and settings.CHECK_LEVEL == "full":
        return code.NAME
    return None


def footer(result: CheckResult) -> str:
    if result.status == "skipped":
        return ""
    mark = "✓" if result.status == "passed" else "⚠"
    detail = result.detail.replace("*", "×").replace("\n", " ")
    return f"\n\n---\n*{mark} {detail[:1].upper()}{detail[1:]}*"


def strip_footers(body: dict) -> None:
    """Clients send our footers back as history; the model shouldn't see or imitate them."""
    for m in body.get("messages") or []:
        if m.get("role") == "assistant" and isinstance(m.get("content"), str):
            m["content"] = _FOOTER.sub("", m["content"])


async def check_answer(checker: str, question: str, answer: str) -> CheckResult:
    t0 = time.perf_counter()
    try:
        if checker == math.NAME:
            result = math.check(answer)
        else:
            async with asyncio.timeout(settings.CHECK_TIMEOUT_S):
                result = await code.check(question, answer, get_client(), settings.CHECK_TIMEOUT_S)
    except TimeoutError:
        result = skipped(checker, "the check took too long")
    except Exception as e:  # noqa: BLE001 — a broken checker must not break the reply
        log.warning("check: %s crashed: %s: %s", checker, type(e).__name__, e)
        result = skipped(checker, "the check crashed")
    result.cost_ms = (time.perf_counter() - t0) * 1000
    return result


def _text(data: dict) -> str:
    return (data.get("message") or {}).get("content") or data.get("response") or ""


def _set_text(data: dict, text: str) -> None:
    if "response" in data and "message" not in data:
        data["response"] = text
    else:
        data.setdefault("message", {"role": "assistant"})["content"] = text


async def apply(response, body: dict, ollama, endpoint: str, route: str, etrace: ExecutionTrace):
    checker = checker_for(route)
    if checker is None or response.status_code != 200:
        return response
    question = get_last_user_text(body)
    if isinstance(response, StreamingResponse):
        response.body_iterator = _checked_stream(response.body_iterator, checker, question, etrace)
        return response
    return await _checked_json(response, checker, question, body, ollama, endpoint, route, etrace)


# ── streaming ────────────────────────────────────────────────────────────────

async def _checked_stream(inner, checker: str, question: str, etrace: ExecutionTrace):
    pending, answer = b"", []
    async for chunk in inner:
        pending += chunk.encode() if isinstance(chunk, str) else chunk
        *lines, pending = pending.split(b"\n")
        for line in lines:
            async for out in _line(line, answer, checker, question, etrace):
                yield out
    if pending:
        async for out in _line(pending, answer, checker, question, etrace):
            yield out


async def _line(line: bytes, answer: list[str], checker: str, question: str, etrace: ExecutionTrace):
    try:
        data = json.loads(line) if line.strip() else None
    except ValueError:
        data = None
    if isinstance(data, dict):
        answer.append(_text(data))
        # eval_count marks a real end of generation; Krishna's own error chunks don't have it
        if data.get("done") and data.get("eval_count"):
            result = await check_answer(checker, question, "".join(answer))
            etrace.check = result.to_dict()
            if note := footer(result):
                extra = {"model": data.get("model"), "created_at": data.get("created_at"), "done": False}
                extra |= {"response": note} if "response" in data else {"message": {"role": "assistant", "content": note}}
                yield json.dumps(extra).encode() + b"\n"
    yield line + b"\n"


# ── non-streaming ────────────────────────────────────────────────────────────

async def _checked_json(response: JSONResponse, checker: str, question: str, body: dict, ollama,
                        endpoint: str, route: str, etrace: ExecutionTrace):
    try:
        data = json.loads(response.body)
    except ValueError:
        return response
    if not isinstance(data, dict) or not data.get("eval_count") or not _text(data):
        return response

    extra = 0
    if checker == math.NAME and route == "MATH" and settings.CHECK_VOTE_SAMPLES > 1 and endpoint == "/api/chat":
        data, extra = await _vote(data, body, ollama, endpoint, route)
    result = await check_answer(checker, question, _text(data))
    if result.status == "failed" and settings.CHECK_MAX_RETRIES > 0 and endpoint == "/api/chat":
        data, result, n = await _retry(data, result, checker, question, body, ollama, endpoint, route)
        extra += n

    etrace.check = result.to_dict() | ({"extra_generations": extra} if extra else {})
    if data.get("model"):
        etrace.actual_model = data["model"]
    _set_text(data, _text(data) + footer(result))
    return JSONResponse(data)


async def _generate(body: dict, ollama, endpoint: str, route: str, **changes) -> dict | None:
    from pipeline import transport
    req = copy.deepcopy({k: v for k, v in body.items() if k not in ("tools", "tool_choice")})
    req["options"] = {**(req.get("options") or {}), **changes.pop("options", {})}
    req |= {**changes, "stream": False}
    rsp = await transport.forward(req, ollama, endpoint, route=route)
    if rsp.status_code != 200:
        return None
    data = json.loads(rsp.body)
    return data if _text(data) else None


async def _retry(data: dict, result: CheckResult, checker: str, question: str, body: dict, ollama,
                 endpoint: str, route: str) -> tuple[dict, CheckResult, int]:
    """Same model with the checker's feedback first, then the next model in the request's chain.
    Keeps the first answer that passes; if none does, the original with its warning."""
    first, first_result, model = data, result, body.get("model")
    messages, used = list(body["messages"]), 0
    for _ in range(settings.CHECK_MAX_RETRIES):
        messages = messages + [{"role": "assistant", "content": _text(data)},
                               {"role": "user", "content": result.feedback}]
        new = await _generate(body, ollama, endpoint, route, messages=messages, model=model)
        used += 1
        if new is None:
            break
        data, result = new, await check_answer(checker, question, _text(new))
        if result.status == "passed":
            return data, result, used
        if result.status == "skipped":
            break
        model = get_next_fallback(route, model) or model
    return first, first_result, used


async def _vote(data: dict, body: dict, ollama, endpoint: str, route: str) -> tuple[dict, int]:
    """Sample until two final numbers agree (at most CHECK_VOTE_SAMPLES). No majority → the first."""
    samples = [data]
    while len(samples) < settings.CHECK_VOTE_SAMPLES:
        new = await _generate(body, ollama, endpoint, route,
                              options={"temperature": VOTE_TEMPERATURE, "seed": len(samples)})
        if new is None:
            break
        value = math.final_number(_text(new))
        for old in samples:
            if value is not None and math.final_number(_text(old)) == value:
                return old, len(samples)
        samples.append(new)
    return data, len(samples) - 1
