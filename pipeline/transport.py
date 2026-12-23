"""
Krishna Runtime — transport layer
Owns all Ollama communication: streaming, fallback, circuit breaking, timeouts.

Non-streaming requests use internal streaming to detect model activity —
the read timeout becomes per-chunk instead of per-entire-response, preventing
false 503s on slow CPU inference.
"""
from __future__ import annotations

import asyncio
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

TOTAL_TIMEOUT_MULTIPLIER = 3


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


# ── Adaptive non-streaming (internal streaming) ─────────────────────────────

async def _collect_stream(
    ollama: httpx.AsyncClient,
    endpoint: str,
    body: dict,
    headers: dict,
    timeout: httpx.Timeout,
) -> tuple[dict | None, int, bool]:
    """
    Send request with stream=True internally, collect chunks, reassemble
    into a single response dict.

    Returns (response_data, status_code, got_first_token).
    - response_data is the reassembled JSON dict, or None on timeout/error.
    - status_code is the HTTP status from Ollama (200 on success).
    - got_first_token indicates whether the model started generating.
    """
    stream_body = {**body, "stream": True}
    total_seconds = timeout.read * TOTAL_TIMEOUT_MULTIPLIER
    content_parts: list[str] = []
    final_data: dict | None = None
    got_first_token = False

    try:
        async with asyncio.timeout(total_seconds):
            async with ollama.stream(
                "POST", endpoint, json=stream_body, headers=headers, timeout=timeout,
            ) as rsp:
                if rsp.status_code != 200:
                    error_chunks = []
                    async for chunk in rsp.aiter_bytes():
                        error_chunks.append(chunk)
                    try:
                        error_data = json.loads(b"".join(error_chunks))
                        return error_data, rsp.status_code, False
                    except (json.JSONDecodeError, ValueError):
                        return None, rsp.status_code, False

                async for chunk in rsp.aiter_bytes():
                    for line in chunk.split(b"\n"):
                        line = line.strip()
                        if not line:
                            continue
                        try:
                            data = json.loads(line)
                        except json.JSONDecodeError:
                            continue

                        if not got_first_token and not data.get("done"):
                            got_first_token = True

                        if endpoint == "/api/chat":
                            content_parts.append(
                                (data.get("message") or {}).get("content", "")
                            )
                        else:
                            content_parts.append(data.get("response", ""))

                        if data.get("done"):
                            final_data = data

    except (httpx.ReadTimeout, TimeoutError):
        log.warning(
            "adaptive: timeout on %s (first_token=%s, limit=%.0fs)",
            body.get("model", "?"), got_first_token, total_seconds,
        )
        return None, 0, got_first_token
    except UPSTREAM_ERRORS as e:
        log.warning("adaptive: %s: %s", type(e).__name__, str(e) or "(no message)")
        return None, 0, got_first_token

    if final_data is None:
        return None, 0, got_first_token

    full_content = "".join(content_parts)
    if endpoint == "/api/chat" and "message" in final_data:
        final_data["message"]["content"] = full_content
    elif endpoint != "/api/chat" and "response" in final_data:
        final_data["response"] = full_content

    return final_data, 200, got_first_token


async def _forward_non_stream(
    body, ollama, endpoint, route, model, headers, timeout, breaker,
) -> JSONResponse:
    data, status, got_first_token = await _collect_stream(
        ollama, endpoint, body, headers, timeout,
    )

    if data is not None:
        if status == 200:
            breaker.record_success(model)
        if log.isEnabledFor(logging.DEBUG):
            content = (data.get("message") or {}).get("content", "")
            log.debug("RESPONSE [%s] model=%s status=%s content=%r",
                      route, model, status, content[:500])
        return JSONResponse(content=data, status_code=status)

    breaker.record_failure(model)
    if got_first_token:
        log.warning(
            "forward: %s started generating but hit total timeout (route=%s)",
            model, route,
        )
    else:
        log.warning("forward: %s produced no tokens before timeout (route=%s)", model, route)

    next_model = get_next_fallback(route, model)
    if next_model:
        body["model"] = next_model
        log.info("pipeline: retrying with fallback %s", next_model)

        data, status, _ = await _collect_stream(
            ollama, endpoint, body, headers, timeout,
        )
        if data is not None:
            if status == 200:
                breaker.record_success(next_model)
            log.info("pipeline: fallback %s succeeded", next_model)
            return JSONResponse(content=data, status_code=status)

        breaker.record_failure(next_model)
        log.warning("pipeline: fallback %s also failed", next_model)

    log.error("pipeline: all upstream attempts exhausted for route %s", route)
    return service_unavailable(model, endpoint, False)


# ── Streaming (direct pass-through with fallback) ───────────────────────────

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
