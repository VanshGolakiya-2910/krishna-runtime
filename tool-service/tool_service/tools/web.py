"""fetch_url and web_search — read the actual pages, return cited passages.

web_search:  SearXNG → top results → fetch top pages in parallel (SSRF-guarded)
             → extract main text → split into passages → BM25-rank against the query
             → best passages per source, numbered [n] with a sources list, within budget.
             Falls back to the search snippet for pages that can't be read.
"""
from __future__ import annotations

import asyncio
import re

import httpx
from pydantic import BaseModel, Field

from tool_service.config import settings
from tool_service.contract import Source, ToolError, ToolResult, tool
from tool_service.extract import main_text, passages, rank
from tool_service.netguard import safe_get

# Untrusted text: strip chat-template tokens that could confuse the model's own format.
_TEMPLATE_TOKENS = re.compile(r"<\|[^|>]{1,40}\|>|\[/?INST\]|<<\/?SYS>>|</?(?:system|assistant|user)>", re.IGNORECASE)


def _clean(s: str) -> str:
    return _TEMPLATE_TOKENS.sub("", s or "").strip()


_REFLIST = re.compile(r"Retrieved \w+ \d|Archived from the original|\bISBN\b|\bdoi:|^\s*[-↑^]\s", re.MULTILINE)


def _is_boilerplate(p: str) -> bool:
    """Reference lists, citation blocks: high keyword overlap, no answer."""
    return len(_REFLIST.findall(p)) >= 2


def _trim(s: str, n: int) -> tuple[str, bool]:
    return (s, False) if len(s) <= n else (s[:n].rsplit(" ", 1)[0] + " …", True)


class FetchArgs(BaseModel):
    url: str = Field(description="Full http(s) URL of the page to read")
    question: str | None = Field(None, description="Optional: what you want from the page — the most relevant passages are returned first")


@tool("fetch_url", "Read a web page and return its main text (ads/menus removed). Use for links the user "
                   "gives you or to read a search result in full.", FetchArgs, timeout_s=25)
async def fetch_url(args: FetchArgs) -> ToolResult:
    page = await safe_get(args.url)
    if page.content_type in ("text/html", "application/xhtml+xml", ""):
        text, meta = main_text(page.text, page.url)
    else:
        text, meta = page.text, {}
    text = _clean(text)
    if not text:
        raise ToolError("The page had no readable text (it may need JavaScript).")
    if args.question:
        chunks = passages(text)
        order = sorted(range(len(chunks)), key=lambda i: -rank(args.question, chunks)[i])
        text = "\n\n".join(chunks[i] for i in order)
    body, truncated = _trim(text, settings.FETCH_MAX_CHARS)
    title = meta.get("title") or page.url
    return ToolResult(
        ok=True, tool="fetch_url", truncated=truncated or page.truncated,
        content=f"[1] {title} ({page.url})\n\n{body}",
        sources=[Source(n=1, title=title, url=page.url, date=meta.get("date"))],
    )


class SearchArgs(BaseModel):
    query: str = Field(description="What to search for. Be specific; include names, places and dates.")


async def _read(client: httpx.AsyncClient, url: str) -> tuple[str, dict]:
    try:
        page = await safe_get(url, client=client)
    except ToolError:
        return "", {}
    if page.content_type not in ("text/html", "application/xhtml+xml", ""):
        return "", {}
    return main_text(page.text, page.url)


@tool("web_search", "Search the web and read the top pages. Returns the most relevant passages with numbered "
                    "citations [n]. Use for current events, recent facts, prices, people, anything that may "
                    "have changed since your training.", SearchArgs, timeout_s=40)
async def web_search(args: SearchArgs) -> ToolResult:
    q = args.query.strip()
    if not q:
        raise ToolError("Empty search query.")
    async with httpx.AsyncClient(timeout=10.0) as sx:
        try:
            r = await sx.get(f"{settings.SEARXNG_BASE_URL}/search", params={"q": q, "format": "json"})
            r.raise_for_status()
            results = r.json().get("results", [])[: settings.SEARCH_RESULTS]
        except (httpx.HTTPError, ValueError) as e:
            raise ToolError(f"Search is unavailable right now ({type(e).__name__}). Answer from what you know and say so.")
    if not results:
        return ToolResult(ok=True, tool="web_search", content=f"No results for '{q}'. Try different or broader terms.")

    fetch_n = settings.SEARCH_FETCH_PAGES
    async with httpx.AsyncClient(timeout=settings.FETCH_TIMEOUT_S, follow_redirects=False,
                                 headers={"User-Agent": settings.FETCH_USER_AGENT}) as client:
        pages = await asyncio.gather(*(_read(client, res.get("url", "")) for res in results[:fetch_n]))

    # Candidate passages: page passages for fetched results, snippets for the rest/failures
    cands: list[tuple[int, str]] = []
    for i, res in enumerate(results):
        text = pages[i][0] if i < fetch_n else ""
        chunks = [c for c in passages(_clean(text)) if not _is_boilerplate(c)] if text else []
        snippet = _clean(res.get("content", ""))
        if not chunks and snippet:
            chunks = [snippet]
        cands.extend((i, c) for c in chunks)
    if not cands:
        return ToolResult(ok=True, tool="web_search", content=f"Results for '{q}' had no readable text.")

    scores = rank(q, [c for _, c in cands])
    # small prior for higher-ranked search results
    scored = sorted(((s + 0.15 * (len(results) - i) / len(results), i, c) for s, (i, c) in zip(scores, cands)), reverse=True)

    budget, used, per_src, picked = settings.SEARCH_MAX_CHARS, 0, {}, []
    for _s, i, c in scored:
        if per_src.get(i, 0) >= settings.SEARCH_PASSAGES_PER_SOURCE:
            continue
        c, _ = _trim(c, 900)
        if used + len(c) > budget:
            continue
        picked.append((i, c))
        per_src[i] = per_src.get(i, 0) + 1
        used += len(c)

    order = list(dict.fromkeys(i for i, _ in picked))           # first-appearance numbering
    num = {src: n for n, src in enumerate(order, 1)}
    sources = []
    for src in order:
        res, meta = results[src], (pages[src][1] if src < fetch_n else {})
        sources.append(Source(n=num[src], title=_clean(meta.get("title") or res.get("title", "")),
                              url=res.get("url", ""), date=meta.get("date") or res.get("publishedDate")))
    lines = [f"Search results for: {q}\n"]
    for i, c in picked:
        lines.append(f"[{num[i]}] {c}")
    lines.append("\nSources:\n" + "\n".join(f"[{s.n}] {s.title} — {s.url}" + (f" ({s.date})" if s.date else "")
                                           for s in sources))
    return ToolResult(ok=True, tool="web_search", content="\n\n".join(lines), sources=sources,
                      truncated=len(picked) < len(cands))
