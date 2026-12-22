"""Readable text from fetched pages, split into passages and ranked against a query."""
from __future__ import annotations

import math
import re
from collections import Counter

import trafilatura

_WORD = re.compile(r"[a-z0-9]+")
_STOP = frozenset(
    "a an and are as at be by for from has have how i in is it its of on or that the this to was "
    "were what when where which who why will with you your do does did can could should would".split()
)


def main_text(html: str, url: str | None = None) -> tuple[str, dict]:
    """(main text, metadata). Falls back to stripped text if trafilatura finds nothing."""
    text = trafilatura.extract(html, url=url, include_comments=False, include_tables=True,
                               favor_precision=True, deduplicate=True) or ""
    meta = {}
    md = trafilatura.extract_metadata(html, default_url=url)
    if md is not None:
        meta = {"title": md.title or "", "date": md.date, "site": md.sitename}
    if not text:
        text = re.sub(r"<[^>]+>", " ", html)
        text = re.sub(r"\s+", " ", text).strip()
    return text, meta


def passages(text: str, target_chars: int = 700) -> list[str]:
    """Paragraph-ish chunks around target_chars, never splitting mid-paragraph unless huge."""
    paras = [p.strip() for p in re.split(r"\n\s*\n|\n", text) if len(p.strip()) > 40]
    out, buf = [], ""
    for p in paras:
        if len(p) > target_chars * 2:
            for i in range(0, len(p), target_chars):
                out.append(p[i:i + target_chars])
            continue
        if buf and len(buf) + len(p) > target_chars:
            out.append(buf)
            buf = ""
        buf = f"{buf}\n{p}".strip()
    if buf:
        out.append(buf)
    return out


def _terms(s: str) -> list[str]:
    return [w for w in _WORD.findall(s.lower()) if w not in _STOP]


def rank(query: str, docs: list[str], k1: float = 1.4, b: float = 0.75) -> list[float]:
    """BM25 scores of docs against query (no external deps; good enough to pick passages)."""
    q = _terms(query)
    if not docs or not q:
        return [0.0] * len(docs)
    toks = [_terms(d) for d in docs]
    avg = sum(map(len, toks)) / len(toks) or 1.0
    df = Counter(t for d in toks for t in set(d))
    n = len(docs)
    scores = []
    for d in toks:
        tf, s = Counter(d), 0.0
        for t in q:
            if t in tf:
                idf = math.log(1 + (n - df[t] + 0.5) / (df[t] + 0.5))
                s += idf * tf[t] * (k1 + 1) / (tf[t] + k1 * (1 - b + b * len(d) / avg))
        scores.append(s)
    return scores
