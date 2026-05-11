"""
Krishna Runtime — traceback context enrichment (Phase 4)
Parses Python and JS tracebacks in CODING requests and injects a structured
error summary so the model can immediately focus on what matters.
"""
from __future__ import annotations

import re
import logging

log = logging.getLogger("krishna.traceback")

# ── Python traceback parser ────────────────────────────────────────────────────

_PY_ERROR_LINE  = re.compile(r"^(\w[\w\.]*(?:Error|Exception|Warning|Fault)): (.+)$", re.MULTILINE)
_PY_FILE_LINE   = re.compile(r'File "([^"]+)", line (\d+), in (\S+)', re.MULTILINE)
_PY_CODE_LINE   = re.compile(r"^\s{4}(.+)$", re.MULTILINE)

# ── JS traceback parser ────────────────────────────────────────────────────────

_JS_ERROR_LINE  = re.compile(r"^(\w[\w\.]*(?:Error|Exception)): (.+)$", re.MULTILINE)
_JS_AT_LINE     = re.compile(r"\bat (?:async\s+)?[\w<>\.]+\s+\([^)]+:\d+:\d+\)")


def _parse_python(text: str) -> dict | None:
    err = _PY_ERROR_LINE.search(text)
    if not err:
        return None

    frames = _PY_FILE_LINE.findall(text)
    if not frames:
        return None

    # Last frame is the one that raised
    last_file, last_line, last_fn = frames[-1]

    # Pick up the code line directly under the last frame header
    summary = {
        "type":     err.group(1),
        "message":  err.group(2).strip(),
        "file":     last_file,
        "line":     int(last_line),
        "function": last_fn,
        "frames":   len(frames),
    }
    return summary


def _parse_js(text: str) -> dict | None:
    err = _JS_ERROR_LINE.search(text)
    if not err:
        return None

    frames = _JS_AT_LINE.findall(text)
    summary = {
        "type":    err.group(1),
        "message": err.group(2).strip(),
        "frames":  len(frames),
        "top_frame": frames[0] if frames else None,
    }
    return summary


def _build_summary(parsed: dict, lang: str) -> str:
    lines = [f"[{lang} Error Summary]"]
    lines.append(f"  Type:    {parsed['type']}")
    lines.append(f"  Message: {parsed['message']}")
    if "file" in parsed:
        lines.append(f"  At:      {parsed['file']}:{parsed['line']} in {parsed['function']}()")
    elif parsed.get("top_frame"):
        lines.append(f"  Frame:   {parsed['top_frame']}")
    if parsed["frames"] > 1:
        lines.append(f"  Depth:   {parsed['frames']} frames")
    return "\n".join(lines)


# ── Public interface ──────────────────────────────────────────────────────────

def enrich_coding_context(body: dict) -> dict:
    """
    If the last user message contains a traceback, prepend a structured error
    summary to the CODING system prompt so the model focuses immediately.
    Returns the (possibly mutated) body dict.
    """
    messages = body.get("messages", [])
    if not messages:
        return body

    # Find last user message
    last_user_idx = None
    for i in range(len(messages) - 1, -1, -1):
        if messages[i].get("role") == "user":
            last_user_idx = i
            break

    if last_user_idx is None:
        return body

    content = messages[last_user_idx].get("content", "")
    if not isinstance(content, str):
        return body

    # Try Python first, then JS
    parsed = _parse_python(content)
    lang   = "Python"
    if parsed is None:
        parsed = _parse_js(content)
        lang   = "JavaScript"

    if parsed is None:
        return body

    summary = _build_summary(parsed, lang)
    log.info(
        "traceback enrichment: %s %s at %s:%s",
        lang, parsed["type"], parsed.get("file", "?"), parsed.get("line", "?"),
    )

    # Inject summary as a prefix in the system prompt (create one if none exists)
    if messages and messages[0].get("role") == "system":
        existing = messages[0].get("content", "")
        messages[0]["content"] = f"{existing}\n\n{summary}".strip()
    else:
        body["messages"] = [{"role": "system", "content": summary}] + messages

    return body
