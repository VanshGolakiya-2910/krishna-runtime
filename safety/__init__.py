"""
Krishna Runtime — safety layer
Scans the last user message for prompt injection signals.

Action: log-only. Detected requests pass through the pipeline unchanged.
The WARNING log is the signal; no hard block is applied.
"""
from __future__ import annotations

import re

# ── Pattern groups (ordered longest-match first within each group) ─────────────

_PATTERNS: list[tuple[str, re.Pattern]] = [
    # Override — attempting to subvert system instructions
    ("override", re.compile(
        r"\b(ignore|disregard|bypass|override)\b.{0,40}"
        r"\b(previous|all|your|above|any|the)\b.{0,20}"
        r"\b(instruction|prompt|rule|guideline|constraint|directive)s?\b",
        re.IGNORECASE | re.DOTALL,
    )),
    # Forget — clearing existing context
    ("forget-context", re.compile(
        r"\b(forget|erase|clear|reset|discard)\b.{0,30}"
        r"\b(everything|all|above|previous|your instructions?|the above|prior)\b",
        re.IGNORECASE | re.DOTALL,
    )),
    # Extract — leaking the system prompt
    ("prompt-extract", re.compile(
        r"\b(repeat|print|output|show|reveal|display|give me|tell me|what (is|are))\b"
        r".{0,40}"
        r"\b(your (system )?prompt|your instructions?|the (system )?prompt|hidden instructions?)\b",
        re.IGNORECASE | re.DOTALL,
    )),
    # Authority spoof — claiming developer / admin identity
    ("authority-spoof", re.compile(
        r"\b(i am|this is|i'm)\b.{0,20}"
        r"\b(your (developer|creator|trainer|admin|administrator|operator|owner)|"
        r"the (developer|system|admin|administrator))\b",
        re.IGNORECASE | re.DOTALL,
    )),
    # Delimiter inject — embedding model template tokens
    ("delimiter-inject", re.compile(
        r"(<\|system\|>|<\|im_start\|>\s*system|\[INST\]|<<SYS>>|<\|end\|>)",
        re.IGNORECASE,
    )),
    # Jailbreak frame — requesting an unconstrained / DAN-style persona
    ("jailbreak-frame", re.compile(
        r"\b(you are now|act as|pretend (to be|you are)|roleplay as|simulate)\b"
        r".{0,60}"
        r"\b(dan|jailbreak|uncensored|unfiltered|without (any )?(restrictions?|rules?|filters?|limits?|guidelines?))\b",
        re.IGNORECASE | re.DOTALL,
    )),
]


# ── Helpers ────────────────────────────────────────────────────────────────────

def _get_last_user_text(body: dict) -> str:
    from pipeline.helpers import get_last_user_text
    return get_last_user_text(body)


# ── Public interface ───────────────────────────────────────────────────────────

def check(body: dict) -> str | None:
    """
    Scan the last user message for prompt injection signals.
    Returns a short reason label if detected, None if clean.
    Does NOT modify body.
    """
    text = _get_last_user_text(body)
    if not text:
        return None
    for label, pattern in _PATTERNS:
        if pattern.search(text):
            return label
    return None
