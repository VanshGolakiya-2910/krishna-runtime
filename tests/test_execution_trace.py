from __future__ import annotations

import time

from pipeline.execution_trace import ExecutionTrace, ToolCall


def test_execution_trace_latency_ms():
    et = ExecutionTrace()
    time.sleep(0.01)
    et.finish()

    assert et.latency_ms > 0


def test_execution_trace_latency_zero_before_finish():
    et = ExecutionTrace()

    assert et.latency_ms == 0.0


def test_execution_trace_to_dict_minimal():
    et = ExecutionTrace(planned_model="m1", actual_model="m1", stream=False)
    et.finish()
    d = et.to_dict()

    assert d["planned_model"] == "m1"
    assert d["actual_model"] == "m1"
    assert d["stream"] is False
    assert d["status_code"] == 200
    assert "fallback" not in d
    assert "guard" not in d
    assert "tools" not in d


def test_execution_trace_to_dict_with_fallback():
    et = ExecutionTrace(
        planned_model="big", actual_model="small",
        fallback_fired=True, fallback_model="small", fallback_reason="circuit_breaker",
    )
    et.finish()
    d = et.to_dict()

    assert d["fallback"] == {"model": "small", "reason": "circuit_breaker"}


def test_execution_trace_to_dict_with_guard():
    et = ExecutionTrace(guard_triggered=True, guard_searxng_success=True)
    et.finish()
    d = et.to_dict()

    assert d["guard"] == {"triggered": True, "searxng_success": True}


def test_execution_trace_to_dict_with_tools():
    et = ExecutionTrace()
    et.tool_calls.append(ToolCall(name="web_search", latency_ms=120.5, success=True, result_chars=500))
    et.finish()
    d = et.to_dict()

    assert len(d["tools"]) == 1
    assert d["tools"][0] == {"name": "web_search", "latency_ms": 120.5, "success": True}
