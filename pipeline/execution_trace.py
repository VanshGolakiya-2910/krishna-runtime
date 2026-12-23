"""Execution trace — tracks what happened during request processing."""
from __future__ import annotations

from dataclasses import dataclass, field
import time


@dataclass
class ToolCall:
    name: str
    latency_ms: float
    success: bool
    result_chars: int = 0


@dataclass
class ExecutionTrace:
    start_time: float = field(default_factory=time.perf_counter)
    end_time: float | None = None

    planned_model: str = ""
    actual_model: str = ""

    fallback_fired: bool = False
    fallback_model: str | None = None
    fallback_reason: str = ""

    guard_triggered: bool = False
    guard_searxng_success: bool | None = None

    tool_calls: list[ToolCall] = field(default_factory=list)
    check: dict | None = None               # answer check (check/): status, checker, detail, cost_ms

    status_code: int = 200
    stream: bool = True

    first_chunk_time: float | None = None   # streaming: when the first body chunk left Krishna
    eval_count: int | None = None           # generated tokens (from Ollama's final chunk)
    eval_duration_ns: int | None = None

    @property
    def latency_ms(self) -> float:
        if self.end_time is None:
            return 0.0
        return round((self.end_time - self.start_time) * 1000, 1)

    @property
    def ttft_ms(self) -> float | None:
        if self.first_chunk_time is None:
            return None
        return round((self.first_chunk_time - self.start_time) * 1000, 1)

    @property
    def gen_tok_s(self) -> float | None:
        if not self.eval_count or not self.eval_duration_ns:
            return None
        return round(self.eval_count / (self.eval_duration_ns / 1e9), 1)

    def finish(self) -> None:
        if self.end_time is None:
            self.end_time = time.perf_counter()

    def record_ollama_stats(self, chunk: dict) -> None:
        """Pick generation stats out of an Ollama response / final stream chunk."""
        if chunk.get("eval_count"):
            self.eval_count = chunk["eval_count"]
            self.eval_duration_ns = chunk.get("eval_duration")

    def to_dict(self) -> dict:
        d = {
            "latency_ms": self.latency_ms,
            "planned_model": self.planned_model,
            "actual_model": self.actual_model,
            "stream": self.stream,
            "status_code": self.status_code,
        }
        if self.ttft_ms is not None:
            d["ttft_ms"] = self.ttft_ms
        if self.eval_count:
            d["eval_count"] = self.eval_count
            d["gen_tok_s"] = self.gen_tok_s
        if self.fallback_fired:
            d["fallback"] = {
                "model": self.fallback_model,
                "reason": self.fallback_reason,
            }
        if self.guard_triggered:
            d["guard"] = {
                "triggered": True,
                "searxng_success": self.guard_searxng_success,
            }
        if self.tool_calls:
            d["tools"] = [
                {"name": tc.name, "latency_ms": tc.latency_ms, "success": tc.success}
                for tc in self.tool_calls
            ]
        if self.check:
            d["check"] = self.check
        return d
