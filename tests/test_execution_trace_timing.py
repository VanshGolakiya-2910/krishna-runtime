"""ExecutionTrace timing: streaming responses finish when the stream ends, not when created."""
from __future__ import annotations

import asyncio
import json

import pytest
from fastapi.responses import JSONResponse, StreamingResponse

from pipeline.execution_trace import ExecutionTrace
from pipeline.stages import _finalize_trace


def _chunk(**kw) -> bytes:
    return json.dumps({"model": "m", "message": {"role": "assistant", "content": "x"}, **kw}).encode() + b"\n"


@pytest.mark.asyncio
async def test_streaming_trace_finishes_after_last_chunk():
    async def body():
        yield _chunk(done=False)
        await asyncio.sleep(0.05)
        yield _chunk(done=True, eval_count=40, eval_duration=2_000_000_000)

    etrace = ExecutionTrace()
    rsp = _finalize_trace(StreamingResponse(body()), {}, etrace)
    assert etrace.end_time is None, "trace must not finish before the stream is consumed"

    chunks = [c async for c in rsp.body_iterator]
    assert len(chunks) == 2
    assert etrace.latency_ms >= 50
    assert etrace.ttft_ms is not None and etrace.ttft_ms < etrace.latency_ms
    assert etrace.eval_count == 40
    assert etrace.gen_tok_s == 20.0
    d = etrace.to_dict()
    assert d["gen_tok_s"] == 20.0 and "ttft_ms" in d


@pytest.mark.asyncio
async def test_trace_finishes_when_client_disconnects_midstream():
    async def body():
        yield _chunk(done=False)
        yield _chunk(done=False)
        yield _chunk(done=True, eval_count=3, eval_duration=1)

    etrace = ExecutionTrace()
    rsp = _finalize_trace(StreamingResponse(body()), {}, etrace)
    it = rsp.body_iterator
    await it.__anext__()
    await it.aclose()            # what Starlette does on disconnect
    assert etrace.end_time is not None
    assert etrace.eval_count is None   # never saw the final chunk


def test_non_streaming_reads_stats_from_body():
    etrace = ExecutionTrace()
    rsp = JSONResponse({"done": True, "eval_count": 10, "eval_duration": 500_000_000})
    assert _finalize_trace(rsp, {}, etrace) is rsp
    assert etrace.end_time is not None
    assert etrace.gen_tok_s == 20.0
