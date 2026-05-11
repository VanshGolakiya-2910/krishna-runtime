"""
Krishna Runtime — transport layer
Owns all Ollama communication: streaming, fallback, circuit breaking, timeouts.
"""
from __future__ import annotations

import json
import logging
from datetime import datetime, timezone

import httpx
from fastapi.responses import StreamingResponse, JSONResponse

from pipeline.circuit_breaker import get_breaker
from pipeline.timeout import get_timeout
from pipeline.fallback import get_next_fallback
from pipeline import interstitial

log = logging.getLogger("krishna.pipeline.transport")

UPSTREAM_ERRORS = (
    httpx.ConnectError,
    httpx.ConnectTimeout,
    httpx.ReadTimeout,
    httpx.RemoteProtocolError,
)


def _make_error_payload(model: str) -> bytes:
    ts = datetime.now(timezone.utc).isoformat()
    return json.dumps({
        "model": model,
        "created_at": ts,
        "message": {"role": "assistant", "content": "All models are temporarily unavailable. Please retry in a minute."},
        "done": True,
        "done_reason": "error",
    }).encode() + b"\n"


def service_unavailable(
    model: str, endpoint: str, stream: bool,
) -> StreamingResponse | JSONResponse:
    if stream:
        return StreamingResponse(
            iter([_make_error_payload(model)]),
            media_type="application/x-ndjson",
            status_code=503,
        )
    return JSONResponse(
        status_code=503,
        content={"error": "All models temporarily unavailable", "model": model},
    )


async def forward(
    body: dict,
    ollama: httpx.AsyncClient,
    endpoint: str,
    route: str = "GENERAL",
) -> StreamingResponse | JSONResponse:
    stream = body.get("stream", True)
    model = body.get("model", "unknown")
    headers = {"Content-Type": "application/json"}
    timeout = get_timeout(route).as_httpx()
    breaker = get_breaker()

    if not stream:
        return await _forward_non_stream(
            body, ollama, endpoint, route, model, headers, timeout, breaker,
        )

    return StreamingResponse(
        _stream_with_fallback(
            body, ollama, endpoint, route, model, headers, timeout, breaker,
        ),
        media_type="application/x-ndjson",
    )


async def _forward_non_stream(
    body, ollama, endpoint, route, model, headers, timeout, breaker,
) -> JSONResponse:
    try:
        rsp = await ollama.post(endpoint, json=body, headers=headers, timeout=timeout)
        breaker.record_success(model)
        data = rsp.json()
        if log.isEnabledFor(logging.DEBUG):
            content = (data.get("message") or {}).get("content", "")
            log.debug("RESPONSE [%s] model=%s status=%s content=%r",
                      route, model, rsp.status_code, content[:500])
        return JSONResponse(content=data, status_code=rsp.status_code)
    except UPSTREAM_ERRORS as e:
        breaker.record_failure(model)
        log.warning("forward: %s: %s", type(e).__name__, str(e) or "(no message)")
        if isinstance(e, httpx.ReadTimeout):
            log.warning("pipeline: ReadTimeout — skipping fallback (prompt likely too large)")
            return service_unavailable(model, endpoint, False)
        next_model = get_next_fallback(route, model)
        if next_model:
            body["model"] = next_model
            log.info("pipeline: retrying with fallback %s", next_model)
            try:
                rsp = await ollama.post(endpoint, json=body, headers=headers, timeout=timeout)
                breaker.record_success(next_model)
                log.info("pipeline: fallback %s succeeded", next_model)
                return JSONResponse(content=rsp.json(), status_code=rsp.status_code)
            except UPSTREAM_ERRORS as e2:
                breaker.record_failure(next_model)
                log.warning("pipeline: fallback %s also failed — %s: %s",
                            next_model, type(e2).__name__, str(e2) or "(no message)")
        log.error("pipeline: all upstream attempts exhausted for route %s", route)
        return service_unavailable(model, endpoint, False)


async def _stream_with_fallback(
    body, ollama, endpoint, route, model, headers, timeout, breaker,
):
    current_model = model
    try:
        async with ollama.stream("POST", endpoint, json=body, headers=headers, timeout=timeout) as rsp:
            async for chunk in rsp.aiter_bytes():
                yield chunk
            breaker.record_success(current_model)
        return
    except UPSTREAM_ERRORS as e:
        breaker.record_failure(current_model)
        log.warning("forward (stream): %s: %s", type(e).__name__, str(e) or "(no message)")
        if isinstance(e, httpx.ReadTimeout):
            log.warning("pipeline: ReadTimeout (stream) — skipping fallback")
            yield _make_error_payload(current_model)
            return

    next_model = get_next_fallback(route, current_model)
    if next_model:
        body["model"] = next_model
        log.info("pipeline: stream fallback %s → %s", current_model, next_model)
        if interstitial.should_emit():
            yield interstitial.make_chunk(next_model, interstitial.INTERSTITIALS["fallback"])
        try:
            async with ollama.stream("POST", endpoint, json=body, headers=headers, timeout=timeout) as rsp:
                async for chunk in rsp.aiter_bytes():
                    yield chunk
                breaker.record_success(next_model)
            log.info("pipeline: stream fallback %s succeeded", next_model)
            return
        except UPSTREAM_ERRORS as e2:
            breaker.record_failure(next_model)
            log.warning("pipeline: stream fallback %s also failed — %s: %s",
                        next_model, type(e2).__name__, str(e2) or "(no message)")

    log.error("pipeline: all stream upstream attempts exhausted for route %s", route)
    yield _make_error_payload(current_model)
