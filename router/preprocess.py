"""
Krishna Runtime — preprocessor (Stage 0)
Builds QueryContext — the shared state object passed through every stage.
"""
from __future__ import annotations

import re
import time
from dataclasses import dataclass

from .trace import RouteTrace, StageResult

_RE_HTML        = re.compile(r"<[^>]+>")
_RE_WHITESPACE  = re.compile(r"\s+")
_RE_TRACEBACK   = re.compile(r"traceback \(most recent call last\)", re.IGNORECASE)
_RE_CODE_BLOCK  = re.compile(r"```")
_RE_SQL         = re.compile(
    r"\b(SELECT\s+.+?\s+FROM|INSERT\s+INTO|CREATE\s+TABLE|"
    r"ALTER\s+TABLE|DROP\s+TABLE|UPDATE\s+\w+\s+SET)\b",
    re.IGNORECASE | re.DOTALL,
)
_RE_URL         = re.compile(r"https?://\S+")
_RE_NUMBERS     = re.compile(r"\b\d+\b")
# Math expression: digits with operators, no alphabetic words mixed in
_RE_MATH_EXPR   = re.compile(r"\d[\d\s]*[\+\-\*\/\^%][\d\s]*\d")


@dataclass
class QueryContext:
    raw_text:       str
    cleaned_text:   str         # lowercased, HTML stripped, whitespace collapsed
    tokens:         list[str]
    has_code_block: bool
    has_url:        bool
    has_numbers:    bool
    has_traceback:  bool
    has_math_expr:  bool
    has_sql:        bool
    message_length: int         # token count


def _extract_last_user_text(body: dict) -> str:
    from pipeline.helpers import get_last_user_text
    return get_last_user_text(body)


def _clean(text: str) -> str:
    text = _RE_HTML.sub(" ", text)
    text = _RE_WHITESPACE.sub(" ", text)
    return text.strip().lower()


def preprocess(body: dict, trace: RouteTrace) -> QueryContext:
    t0 = time.perf_counter()

    raw     = _extract_last_user_text(body)
    cleaned = _clean(raw)
    tokens  = cleaned.split()

    ctx = QueryContext(
        raw_text       = raw,
        cleaned_text   = cleaned,
        tokens         = tokens,
        has_code_block = bool(_RE_CODE_BLOCK.search(raw)),
        has_url        = bool(_RE_URL.search(raw)),
        has_numbers    = bool(_RE_NUMBERS.search(raw)),
        has_traceback  = bool(_RE_TRACEBACK.search(raw)),
        has_math_expr  = bool(_RE_MATH_EXPR.search(raw)),
        has_sql        = bool(_RE_SQL.search(raw)),
        message_length = len(tokens),
    )

    structural_flags = [
        name for name, flag in (
            ("traceback",   ctx.has_traceback),
            ("code_block",  ctx.has_code_block),
            ("sql",         ctx.has_sql),
            ("math_expr",   ctx.has_math_expr),
            ("url",         ctx.has_url),
        ) if flag
    ]

    trace.query_preview = cleaned[:80]
    trace.preprocess = StageResult(
        scores     = {"token_count": float(ctx.message_length)},
        fired      = ",".join(structural_flags) if structural_flags else None,
        latency_ms = round((time.perf_counter() - t0) * 1000, 3),
    )

    return ctx
