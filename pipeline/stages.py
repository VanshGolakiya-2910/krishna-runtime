"""
Krishna Runtime — pipeline stages (Phase 2)
Each stage is a thin wrapper that replaces an inline block from the old orchestrator.
"""
from __future__ import annotations

import json
import logging
import time

import httpx
from fastapi.responses import StreamingResponse, JSONResponse

from config.settings import settings
from router.planner import ExecutionPlan, build_plan
from router.trace import RouteTrace, emit as emit_trace
from safety import check as safety_check
from router.router import classify
from router.tool_router import select_tools
from routes import RouteRegistry
from pipeline.math_solver import try_solve
from pipeline.traceback import enrich_coding_context
from tools.executor import execute as execute_tool
from pipeline.context_selector import trim
from pipeline import hallucination_guard
from pipeline import interstitial
from pipeline import transport
from pipeline.circuit_breaker import get_breaker
from pipeline.timeout import get_timeout
from pipeline.fallback import get_available_model
from pipeline.execution_trace import ExecutionTrace, ToolCall

log = logging.getLogger("krishna.pipeline")


class SafetyStage:
    name = "safety"

    def applies(self, body: dict, plan: ExecutionPlan | None) -> bool:
        return settings.SAFETY_ENABLED

    async def run(self, body: dict, plan: ExecutionPlan | None, ctx: dict):
        reason = safety_check(body)
        if reason:
            log.warning("safety: injection signal detected — %s", reason)
        return None


TITLE_SENTINEL = "<<KRISHNA:TITLE>>"


class TitleDetectStage:
    """Short-circuit Open WebUI title-generation requests.

    Open WebUI's title-gen prompt template is configured to start with the
    sentinel <<KRISHNA:TITLE>>. When detected in a user or system message,
    we bypass the router entirely and emit a TITLE ExecutionPlan, pointing
    the request at the smallest model with our own tight title prompt.
    The sentinel itself is stripped from the message so the model sees only
    the conversation content.
    """

    name = "title_detect"

    def applies(self, body: dict, plan: ExecutionPlan | None) -> bool:
        return plan is None

    async def run(self, body: dict, plan: ExecutionPlan | None, ctx: dict) -> ExecutionPlan | None:
        messages = body.get("messages", [])
        for msg in messages:
            if msg.get("role") not in ("user", "system"):
                continue
            content = msg.get("content", "")
            if not isinstance(content, str):
                continue
            if content.lstrip().startswith(TITLE_SENTINEL):
                stripped = content.lstrip()[len(TITLE_SENTINEL):].lstrip()
                msg["content"] = stripped
                return _build_title_plan(body)
        return None


class ClassifyStage:
    name = "classify"

    def applies(self, body: dict, plan: ExecutionPlan | None) -> bool:
        return plan is None

    async def run(self, body: dict, plan: ExecutionPlan | None, ctx: dict) -> ExecutionPlan:
        original_model = body.get("model", settings.MODEL_GENERAL)
        new_plan = await classify(body)
        log.info(
            "pipeline: route=%s band=%s model=%s→%s",
            new_plan.route, new_plan.confidence_band, original_model, new_plan.model,
        )
        return new_plan


def _build_title_plan(body: dict) -> ExecutionPlan:
    start = time.perf_counter()
    defn  = RouteRegistry.get("TITLE")
    model = getattr(settings, defn.model, defn.model)
    plan  = build_plan(
        route      = "TITLE",
        confidence = 1.0,
        band       = "LOCK",
        method     = "title_sentinel",
        model      = model,
        scores     = {},
    )
    original_model = body.get("model", settings.MODEL_GENERAL)
    log.info(
        "pipeline: route=TITLE band=LOCK model=%s→%s method=title_sentinel",
        original_model, model,
    )
    trace = RouteTrace()
    trace.query_preview    = ""
    trace.final_route      = "TITLE"
    trace.confidence_band  = "LOCK"
    trace.confidence_score = 1.0
    trace.model            = model
    trace.method           = "title_sentinel"
    emit_trace(trace, start)
    return plan


class ModelSwapStage:
    name = "model_swap"

    def applies(self, body: dict, plan: ExecutionPlan | None) -> bool:
        return plan is not None

    async def run(self, body: dict, plan: ExecutionPlan | None, ctx: dict):
        body["model"] = plan.model
        return None


class ToolRouterStage:
    name = "tool_router"

    def applies(self, body: dict, plan: ExecutionPlan | None) -> bool:
        return plan is not None

    async def run(self, body: dict, plan: ExecutionPlan | None, ctx: dict):
        select_tools(body, plan.route, plan.confidence_band)
        return None


class MathSolverStage:
    name = "math_solver"

    def applies(self, body: dict, plan: ExecutionPlan | None) -> bool:
        return plan is not None and plan.route == "MATH" and settings.MATH_SOLVER_ENABLED

    async def run(self, body: dict, plan: ExecutionPlan | None, ctx: dict):
        solved = try_solve(body, ctx["endpoint"])
        return solved  # None = continue, Response = early exit


class TracebackEnricherStage:
    name = "traceback_enricher"

    def applies(self, body: dict, plan: ExecutionPlan | None) -> bool:
        return plan is not None and plan.route == "CODING"

    async def run(self, body: dict, plan: ExecutionPlan | None, ctx: dict):
        enrich_coding_context(body)
        return None


class ContextTrimStage:
    name = "context_trim"

    def applies(self, body: dict, plan: ExecutionPlan | None) -> bool:
        return plan is not None

    async def run(self, body: dict, plan: ExecutionPlan | None, ctx: dict):
        trim(body, plan.memory_mode)
        return None


class PromptBuilderStage:
    name = "prompt_builder"

    def applies(self, body: dict, plan: ExecutionPlan | None) -> bool:
        return plan is not None

    async def run(self, body: dict, plan: ExecutionPlan | None, ctx: dict):
        if plan.system_prompt:
            _inject_system_prompt(body, plan.system_prompt)

        body.setdefault("options", {})
        if "temperature" not in body["options"] and plan.temperature is not None:
            body["options"]["temperature"] = plan.temperature

        if plan.think is not None:
            body.setdefault("options", {}).setdefault("think", plan.think)

        _log_prompt(body, plan.route, plan.confidence_band)
        return None


class InferenceStage:
    name = "inference"

    def applies(self, body: dict, plan: ExecutionPlan | None) -> bool:
        return plan is not None

    async def run(self, body: dict, plan: ExecutionPlan | None, ctx: dict):
        ollama = ctx["ollama"]
        endpoint = ctx["endpoint"]
        route = plan.route
        model = body["model"]

        etrace = ExecutionTrace()
        etrace.planned_model = model
        etrace.stream = body.get("stream", True)
        ctx["execution_trace"] = etrace

        available = get_available_model(route, model)
        if available is None:
            log.warning("pipeline: all models exhausted for %s — returning 503", route)
            etrace.status_code = 503
            etrace.finish()
            _attach_execution_trace(ctx, etrace)
            return transport.service_unavailable(model, endpoint, body.get("stream", True))
        if available != model:
            body["model"] = available
            log.info("pipeline: circuit open on %s, using fallback %s", model, available)
            etrace.fallback_fired = True
            etrace.fallback_model = available
            etrace.fallback_reason = "circuit_breaker"

        etrace.actual_model = body["model"]

        if settings.TOOLS_ENABLED and body.get("tools"):
            response = await _run_with_tools(body, ollama, endpoint, route=route, etrace=etrace)
            etrace.finish()
            _attach_execution_trace(ctx, etrace)
            return response

        if hallucination_guard.should_guard(route):
            response = await _forward_with_guard(body, ollama, endpoint, route=route, etrace=etrace)
            etrace.finish()
            _attach_execution_trace(ctx, etrace)
            return response

        response = await transport.forward(body, ollama, endpoint, route=route)
        etrace.finish()
        _attach_execution_trace(ctx, etrace)
        return response


# ── Stage list (order matters) ────────────────────────────────────────────────

STAGES = [
    SafetyStage(),
    TitleDetectStage(),
    ClassifyStage(),
    ModelSwapStage(),
    ToolRouterStage(),
    MathSolverStage(),
    TracebackEnricherStage(),
    ContextTrimStage(),
    PromptBuilderStage(),
    InferenceStage(),
]


# ── Shared helpers (used by stages above) ─────────────────────────────────────

def _attach_execution_trace(ctx: dict, etrace: ExecutionTrace) -> None:
    request = ctx.get("request")
    if request is None:
        return
    plan = getattr(request.state, "krishna_plan", None)
    if plan is None:
        return
    trace_dict = getattr(plan, "_trace_dict", None)
    if trace_dict is not None:
        trace_dict["execution"] = etrace.to_dict()


def _inject_system_prompt(body: dict, system_prompt: str) -> None:
    messages = body.get("messages", [])
    if messages and messages[0].get("role") == "system":
        existing = messages[0].get("content", "")
        messages[0]["content"] = f"{system_prompt}\n\n{existing}".strip()
    else:
        body["messages"] = [{"role": "system", "content": system_prompt}] + messages


def _log_prompt(body: dict, route: str, band: str) -> None:
    if not log.isEnabledFor(logging.DEBUG):
        return

    model   = body.get("model", "?")
    stream  = body.get("stream", True)
    tools   = [t.get("function", {}).get("name", "?") for t in body.get("tools", [])]
    think   = body.get("options", {}).get("think")
    msgs    = body.get("messages", [])
    total_chars = sum(len(m.get("content", "")) if isinstance(m.get("content"), str) else 0 for m in msgs)

    lines = [
        f"──── PROMPT [{route}/{band}] model={model} stream={stream} msgs={len(msgs)} chars={total_chars}"
        + (f" think={think}" if think is not None else "")
        + (f" tools={tools}" if tools else ""),
    ]
    if msgs:
        for m in msgs:
            role    = m.get("role", "?")
            content = m.get("content", "")
            if isinstance(content, list):
                text = " | ".join(
                    p.get("text", "<non-text>") for p in content if isinstance(p, dict)
                )
            else:
                text = content
            lines.append(f"  [{role}] {text}")
    elif body.get("prompt"):
        lines.append(f"  [prompt] {body['prompt']}")
    else:
        lines.append("  (no messages)")

    lines.append("────")
    log.debug("\n".join(lines))


async def _run_with_tools(
    body:     dict,
    ollama:   httpx.AsyncClient,
    endpoint: str,
    route:    str = "",
    etrace:   ExecutionTrace | None = None,
) -> StreamingResponse | JSONResponse:
    original_stream = body.get("stream", True)
    headers = {"Content-Type": "application/json"}
    timeout = get_timeout(route).as_httpx()
    breaker = get_breaker()
    model   = body.get("model", "unknown")
    MAX_ROUNDS = 3
    interstitial_chunks: list[bytes] = []

    for round_num in range(MAX_ROUNDS):
        body["stream"] = False
        try:
            rsp = await ollama.post(endpoint, json=body, headers=headers, timeout=timeout)
            breaker.record_success(model)
        except transport.UPSTREAM_ERRORS as e:
            breaker.record_failure(model)
            log.warning("run_with_tools: round %d — %s: %s", round_num + 1, type(e).__name__, e or "(no message)")
            if isinstance(e, httpx.ReadTimeout):
                log.warning("pipeline: ReadTimeout in tool loop — skipping retry")
            return transport.service_unavailable(model, endpoint, original_stream)

        if rsp.status_code != 200:
            return JSONResponse(content=rsp.json(), status_code=rsp.status_code)

        data        = rsp.json()
        message     = data.get("message", {})
        tool_calls  = message.get("tool_calls", [])

        if not tool_calls:
            if hallucination_guard.should_guard(route):
                text = (message.get("content") or "") or (data.get("response") or "")
                if hallucination_guard.detect_uncertainty(text):
                    log.info("tools: model skipped web_search and gave uncertain answer — guard fallback")
                    body["stream"] = original_stream
                    return await _forward_with_guard(body, ollama, endpoint, route=route)

            if original_stream:
                return StreamingResponse(
                    iter([json.dumps(data).encode() + b"\n"]),
                    media_type="application/x-ndjson",
                )
            return JSONResponse(content=data, status_code=200)

        body["messages"].append({
            "role":       "assistant",
            "content":    message.get("content", ""),
            "tool_calls": tool_calls,
        })

        for tc in tool_calls:
            fn     = tc.get("function", {})
            name   = fn.get("name", "")
            args   = fn.get("arguments", {})
            if original_stream and interstitial.should_emit() and not interstitial_chunks:
                msg = interstitial.INTERSTITIALS.get(name, interstitial.INTERSTITIALS["tool_call"])
                interstitial_chunks.append(interstitial.make_chunk(model, msg))
            t0 = time.perf_counter()
            result = await execute_tool(name, args)
            tc_latency = round((time.perf_counter() - t0) * 1000, 1)
            body["messages"].append({"role": "tool", "content": result})
            log.info("tools: executed %r → %d chars (%.0fms)", name, len(result), tc_latency)
            if etrace is not None:
                etrace.tool_calls.append(ToolCall(
                    name=name, latency_ms=tc_latency,
                    success=True, result_chars=len(result),
                ))

    body["stream"] = original_stream
    body.pop("tools",       None)
    body.pop("tool_choice", None)

    if original_stream and interstitial_chunks:
        inner = await transport.forward(body, ollama, endpoint, route=route)

        async def _with_interstitials():
            for chunk in interstitial_chunks:
                yield chunk
            async for chunk in inner.body_iterator:
                yield chunk

        return StreamingResponse(_with_interstitials(), media_type="application/x-ndjson")

    return await transport.forward(body, ollama, endpoint, route=route)


async def _forward_with_guard(
    body:     dict,
    ollama:   httpx.AsyncClient,
    endpoint: str,
    route:    str = "GENERAL",
    etrace:   ExecutionTrace | None = None,
) -> StreamingResponse | JSONResponse:
    if etrace is not None:
        etrace.guard_triggered = True
    if body.get("stream", True):
        return StreamingResponse(
            hallucination_guard.guarded_stream(body, ollama, endpoint),
            media_type="application/x-ndjson",
        )
    try:
        data, status = await hallucination_guard.guarded_non_stream(body, ollama, endpoint)
        if etrace is not None:
            etrace.guard_searxng_success = status == 200
        return JSONResponse(content=data, status_code=status)
    except (httpx.ReadTimeout, httpx.ConnectTimeout):
        log.warning("guard: non-stream timeout — falling back to direct forward")
        if etrace is not None:
            etrace.guard_searxng_success = False
        return await transport.forward(body, ollama, endpoint, route=route)
