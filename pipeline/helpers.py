"""
Krishna Runtime — shared pipeline helpers
Single canonical implementations of functions previously duplicated
across orchestrator.py, math_solver.py, tools.py, and safety/__init__.py.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone

from fastapi.responses import JSONResponse, StreamingResponse


def get_last_user_text(body: dict) -> str:
    """Extract the last user message text. Handles string, multimodal list, and /api/generate prompt fallback."""
    for msg in reversed(body.get("messages", [])):
        if msg.get("role") != "user":
            continue
        content = msg.get("content", "")
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            texts = [p.get("text", "") for p in content
                     if isinstance(p, dict) and p.get("type") == "text"]
            joined = " ".join(t for t in texts if t)
            if joined:
                return joined
    return body.get("prompt", "")


def make_ollama_response(
    model: str, answer: str, endpoint: str, stream: bool,
) -> StreamingResponse | JSONResponse:
    """Build an Ollama-compatible response envelope for direct answers (no LLM call)."""
    ts = datetime.now(timezone.utc).isoformat()

    if endpoint == "/api/chat":
        if stream:
            lines = [
                json.dumps({"model": model, "created_at": ts,
                            "message": {"role": "assistant", "content": answer}, "done": False}),
                json.dumps({"model": model, "created_at": ts,
                            "message": {"role": "assistant", "content": ""},
                            "done": True, "done_reason": "stop"}),
            ]
            return StreamingResponse(
                iter([("\n".join(lines) + "\n").encode()]),
                media_type="application/x-ndjson",
            )
        return JSONResponse({
            "model": model, "created_at": ts,
            "message": {"role": "assistant", "content": answer},
            "done": True, "done_reason": "stop",
        })

    # /api/generate
    if stream:
        lines = [
            json.dumps({"model": model, "created_at": ts, "response": answer, "done": False}),
            json.dumps({"model": model, "created_at": ts, "response": "",
                        "done": True, "done_reason": "stop"}),
        ]
        return StreamingResponse(
            iter([("\n".join(lines) + "\n").encode()]),
            media_type="application/x-ndjson",
        )
    return JSONResponse({
        "model": model, "created_at": ts,
        "response": answer, "done": True, "done_reason": "stop",
    })
