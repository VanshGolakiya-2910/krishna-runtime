"""Does LLM escalation beat the learned router on its own MEDIUM-band cases?

    uv run python -m devtools.eval_escalation --model qwen3:8b [--ollama http://localhost:11434]

Uses dev+test splits only. Compares: learned router alone, LLM choosing between the
learned top-2 ("pairwise"), and the existing open 7-way LLM classifier. Run this on new
hardware/models before enabling escalation (router.router skips the LLM classifier
whenever the learned router decided).
"""
from __future__ import annotations

import argparse
import asyncio
import os
import sys
import time

import httpx

from devtools.eval_data import assign_splits, entry_body, find_leaks, load_corpus, load_prototypes

DESC = {
    "CODING": "programming, debugging, code", "MATH": "calculations, equations, maths problems",
    "CREATIVE": "stories, poems, creative writing",
    "REASONING": "analysis, tradeoffs, decisions, explaining complex topics",
    "SEARCH": "current events, news, live facts to look up", "WEATHER": "weather for a place",
    "GENERAL": "chit-chat, simple questions, anything else",
}


async def _ask(client, url, model, prompt, system=None) -> str:
    body = {"model": model, "prompt": prompt, "stream": False, "options": {"temperature": 0, "num_predict": 8}}
    if system:
        body["system"] = system
    if model.startswith("qwen3"):
        body["think"] = False
    rsp = await client.post(f"{url}/api/generate", json=body, timeout=180)
    return rsp.json().get("response", "").strip().upper()


async def run(model: str, url: str) -> int:
    os.environ.setdefault("SEMANTIC_V2_ENABLED", "true")
    os.environ.setdefault("LEARNED_ROUTER_ENABLED", "true")
    from config.settings import settings
    from router import embeddings, learned, llm_classifier
    from router.router import _ensure_prototypes, classify
    from router.trace import init_buffer

    init_buffer(10)
    embeddings.init(settings.EMBEDDING_MODEL)
    embeddings.build_prototype_centroids(_ensure_prototypes())
    if not learned.load(settings.LEARNED_ROUTER_PATH):
        print("✗ learned router model missing — run devtools.train_router")
        return 1

    corpus = load_corpus()
    splits = assign_splits(corpus, find_leaks(corpus, load_prototypes()))
    rows = []
    async with httpx.AsyncClient() as client:
        await _ask(client, url, model, "warm up")
        for e in corpus:
            if splits[e["id"]] not in ("dev", "test") or not e["query"]:
                continue
            plan = await classify(entry_body(e))
            if plan.confidence_band != "MEDIUM":
                continue
            probs = plan._trace_dict["learned"]["scores"]
            a, b = sorted(probs, key=probs.get, reverse=True)[:2]
            t0 = time.perf_counter()
            pw = await _ask(client, url, model,
                            f"Classify the user's message as exactly one of: {a} ({DESC[a]}) or {b} ({DESC[b]}).\n"
                            f"Message: {e['query'][:500]}\nAnswer with only {a} or {b}.")
            pw = a if a in pw else b if b in pw else None
            o7 = await _ask(client, url, model, e["query"][:500], system=llm_classifier._SYSTEM_PROMPT)
            rows.append({"truth": e["route"], "learned": plan.route, "pairwise": pw,
                         "open7": o7 if o7 in DESC else None, "top2": (a, b),
                         "secs": (time.perf_counter() - t0) / 2})

    if not rows:
        print("no MEDIUM-band cases in dev+test")
        return 0
    n = len(rows)

    def acc(key):
        return sum(r["truth"] == r[key] for r in rows) / n

    print(f"model={model}  MEDIUM cases (dev+test)={n}  avg LLM call={sum(r['secs'] for r in rows) / n:.2f}s")
    print(f"  learned alone        : {acc('learned'):.1%}")
    print(f"  LLM pairwise (top-2) : {acc('pairwise'):.1%}   "
          f"(ceiling: truth in top-2 = {sum(r['truth'] in r['top2'] for r in rows) / n:.1%})")
    print(f"  LLM open 7-way       : {acc('open7'):.1%}")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--ollama", default="http://localhost:11434")
    args = ap.parse_args(argv)
    return asyncio.run(run(args.model, args.ollama))


if __name__ == "__main__":
    sys.exit(main())
