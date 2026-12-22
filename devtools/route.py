"""Inspect router decisions without Ollama.

    uv run python -m devtools.route "explain monads in haskell"
    uv run python -m devtools.route -i                 # interactive
    uv run python -m devtools.route --json "query"     # full trace as JSON
    uv run python -m devtools.route --profile laptop-cpu "query"
"""
from __future__ import annotations

import argparse
import asyncio
import json
import logging
import sys

from devtools import apply_profile

_STAGES = ("semantic_v2", "intent", "domain", "structure", "context_bias", "conflict", "confidence")


def _init_router():
    from config.settings import settings
    from router import embeddings, reranker
    from router.router import _ensure_prototypes
    from router.trace import init_buffer

    init_buffer(50)
    if settings.SEMANTIC_V2_ENABLED and embeddings.init(settings.EMBEDDING_MODEL):
        embeddings.build_prototype_centroids(_ensure_prototypes())
    if settings.LEARNED_ROUTER_ENABLED:
        from router import learned
        if not embeddings.is_available():
            embeddings.init(settings.EMBEDDING_MODEL)
        learned.load(settings.LEARNED_ROUTER_PATH)
    if settings.RERANKER_ENABLED:
        reranker.init(settings.RERANKER_MODEL)
    return settings


def _fmt_scores(scores: dict) -> str:
    top = sorted(((k, v) for k, v in scores.items() if v), key=lambda kv: -kv[1])[:4]
    return "  ".join(f"{k}={v:.2f}" for k, v in top) or "-"


def _print_plan(query: str, plan, as_json: bool) -> None:
    trace = plan._trace_dict or {}
    if as_json:
        print(json.dumps({"query": query, "plan": {
            "route": plan.route, "band": plan.confidence_band, "confidence": plan.confidence,
            "model": plan.model, "method": plan.method, "temperature": plan.temperature,
            "memory_mode": plan.memory_mode, "think": plan.think,
        }, "trace": trace}, indent=2, default=str))
        return

    print(f"\n  {query!r}")
    print(f"  → {plan.route}  band={plan.confidence_band}  conf={plan.confidence:.3f}  "
          f"method={plan.method}  model={plan.model}  "
          f"({trace.get('total_latency_ms', 0):.1f} ms)")
    for stage in (*_STAGES, "learned", "reranker", "llm_classifier"):
        res = trace.get(stage)
        if not res:
            continue
        fired = f"  [{res['fired']}]" if res.get("fired") else ""
        print(f"    {stage:<14} {_fmt_scores(res.get('scores') or {})}{fired}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("query", nargs="*", help="query text (omit with -i)")
    ap.add_argument("--profile", help="hardware profile (profiles/<name>.env)")
    ap.add_argument("-i", "--interactive", action="store_true")
    ap.add_argument("--json", action="store_true", help="print full trace as JSON")
    ap.add_argument("-v", "--verbose", action="store_true", help="show router logs")
    args = ap.parse_args(argv)

    apply_profile(args.profile)
    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING)
    settings = _init_router()
    from router.router import classify

    import os
    print(f"profile={os.environ.get('KRISHNA_PROFILE') or '(none)'}  semantic_v2={settings.SEMANTIC_V2_ENABLED}  "
          f"learned={settings.LEARNED_ROUTER_ENABLED}  reranker={settings.RERANKER_ENABLED}  llm_classifier={settings.LLM_CLASSIFIER_ENABLED}",
          file=sys.stderr)

    def run(q: str) -> None:
        plan = asyncio.run(classify({"messages": [{"role": "user", "content": q}]}))
        _print_plan(q, plan, args.json)

    if args.query:
        run(" ".join(args.query))
    if args.interactive or not args.query:
        try:
            while True:
                q = input("\nroute> ").strip()
                if q in ("exit", "quit"):
                    break
                if q:
                    run(q)
        except (EOFError, KeyboardInterrupt):
            print()
    return 0


if __name__ == "__main__":
    sys.exit(main())
