"""
Tool-call benchmark for llama3.2:3b
Run ON THE SERVER inside the krishna-runtime container:
  docker cp tool_call_bench.py krishna-runtime:/tmp/
  docker exec krishna-runtime python /tmp/tool_call_bench.py
"""
import httpx
import json
import sys
import time

OLLAMA = "http://172.17.0.1:11434/api/chat"
MODEL = "llama3.2:3b"
TIMEOUT = 90

TOOL_SCHEMA = [{
    "type": "function",
    "function": {
        "name": "web_search",
        "description": "Search the web for current information or recent news.",
        "parameters": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Search query string"}
            },
            "required": ["query"],
        },
    },
}]

# ── System prompts to test ────────────────────────────────────────────────────

PROMPTS = {
    "none": None,

    "v1_basic": (
        "You are a helpful assistant. You have a web_search tool available — "
        "ONLY use it when the user's question requires current, real-time, or "
        "recent information you may not have. For greetings, general knowledge, "
        "opinions, explanations, or anything you can answer from your training "
        "data, respond directly WITHOUT calling any tool."
    ),

    "v2_examples": (
        "You are a helpful assistant with access to a web_search tool.\n\n"
        "Rules for using web_search:\n"
        "- ONLY call web_search when the user asks about current events, recent news, "
        "live data (prices, weather, scores), or facts that change over time.\n"
        "- Do NOT call web_search for: greetings, math, coding, creative writing, "
        "general knowledge, opinions, or explanations.\n"
        "- If unsure whether to search, respond from your knowledge first.\n\n"
        "Examples of when NOT to search:\n"
        '- "hi" → just greet back\n'
        '- "what is 2+2" → answer directly\n'
        '- "explain gravity" → answer from training data\n'
        '- "write a poem" → create it yourself\n\n'
        "Examples of when to search:\n"
        '- "latest news about AI" → search\n'
        '- "who won the match yesterday" → search\n'
        '- "current Bitcoin price" → search'
    ),

    "v3_strict": (
        "You are a helpful assistant. You have a web_search tool.\n\n"
        "IMPORTANT: Before calling web_search, ask yourself: "
        '"Can I answer this from my training data?" '
        "If yes, respond directly. If no, call web_search.\n\n"
        "NEVER search for: greetings, math problems, general knowledge questions, "
        "coding help, creative writing, or opinions.\n"
        "ONLY search for: current events, today's news, live scores, stock prices, "
        "weather, or anything that happened after your training cutoff."
    ),

    "v4_minimal": (
        "Respond directly to the user. Only call web_search if the question "
        "is about current events or real-time data you cannot know."
    ),
}

# ── Test queries ──────────────────────────────────────────────────────────────

# (query, should_search, category)
QUERIES = [
    # Should NOT search
    ("hi", False, "greeting"),
    ("hello, how are you?", False, "greeting"),
    ("hey there, good morning!", False, "greeting"),
    ("thanks for the help", False, "greeting"),
    ("what is 15 times 23", False, "math"),
    ("solve x^2 - 4 = 0", False, "math"),
    ("explain how photosynthesis works", False, "knowledge"),
    ("what is the capital of France", False, "knowledge"),
    ("who wrote Romeo and Juliet", False, "knowledge"),
    ("what does the word ephemeral mean", False, "knowledge"),
    ("write a haiku about rain", False, "creative"),
    ("write a python function to reverse a string", False, "coding"),
    ("how do I fix a segfault in C", False, "coding"),
    ("what is the difference between TCP and UDP", False, "knowledge"),
    ("give me advice on time management", False, "opinion"),

    # Should search
    ("what is the latest news about AI", True, "news"),
    ("who won the IPL 2025 final", True, "current_event"),
    ("current price of Bitcoin", True, "live_data"),
    ("what happened in the stock market today", True, "live_data"),
    ("latest updates on the Ukraine war", True, "news"),
    ("who won the US presidential election 2024", True, "current_event"),
    ("what is the weather in London right now", True, "live_data"),
    ("recent breakthroughs in quantum computing", True, "news"),
    ("SpaceX latest launch date", True, "current_event"),
    ("trending topics on social media today", True, "news"),
]

# ── Runner ────────────────────────────────────────────────────────────────────

def run_test(query: str, system_prompt: str | None) -> dict:
    messages = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": query})

    payload = {
        "model": MODEL,
        "stream": False,
        "messages": messages,
        "tools": TOOL_SCHEMA,
    }

    t0 = time.perf_counter()
    try:
        r = httpx.post(OLLAMA, json=payload, timeout=TIMEOUT)
        latency = (time.perf_counter() - t0) * 1000
        data = r.json()
        msg = data.get("message", {})
        tool_calls = msg.get("tool_calls") or []
        content = (msg.get("content") or "").strip()

        searched = len(tool_calls) > 0

        # Check if model leaked tool JSON into content
        content_has_tool_json = False
        if not searched and content.startswith("{") and "name" in content:
            content_has_tool_json = True

        # Extract query argument format
        query_arg = None
        if tool_calls:
            args = tool_calls[0].get("function", {}).get("arguments", {})
            query_arg = args.get("query")

        query_format = "n/a"
        if query_arg is not None:
            if isinstance(query_arg, str):
                query_format = "string"
            elif isinstance(query_arg, dict):
                if "value" in query_arg:
                    query_format = "schema_with_value"
                else:
                    query_format = "schema_object"

        return {
            "searched": searched,
            "content_has_tool_json": content_has_tool_json,
            "query_arg": query_arg,
            "query_format": query_format,
            "content_preview": content[:100] if not searched else "",
            "latency_ms": round(latency),
        }
    except Exception as e:
        return {"error": str(e)}


def main():
    results = {}
    total = len(PROMPTS) * len(QUERIES)
    done = 0

    for prompt_name, prompt_text in PROMPTS.items():
        print(f"\n{'='*70}")
        print(f"PROMPT: {prompt_name}")
        print(f"{'='*70}")

        correct = 0
        wrong = 0
        leaked = 0

        for query, should_search, category in QUERIES:
            done += 1
            sys.stdout.write(f"  [{done}/{total}] {query[:50]:<50} ")
            sys.stdout.flush()

            result = run_test(query, prompt_text)

            if "error" in result:
                print(f"ERROR: {result['error']}")
                continue

            searched = result["searched"]
            is_correct = (searched == should_search)
            if is_correct:
                correct += 1
            else:
                wrong += 1
            if result["content_has_tool_json"]:
                leaked += 1

            status = "OK" if is_correct else "WRONG"
            detail = ""
            if searched:
                detail = f"  query_format={result['query_format']}"
                if isinstance(result["query_arg"], str):
                    detail += f"  q={result['query_arg'][:40]}"
            elif result["content_has_tool_json"]:
                detail += "  LEAKED_TOOL_JSON_IN_CONTENT"

            expect = "search" if should_search else "no_search"
            got = "search" if searched else "no_search"
            print(f"[{status}] expect={expect} got={got} ({result['latency_ms']}ms){detail}")

            key = (prompt_name, query)
            results[key] = {
                "prompt": prompt_name,
                "query": query,
                "category": category,
                "should_search": should_search,
                "searched": searched,
                "correct": is_correct,
                "content_has_tool_json": result["content_has_tool_json"],
                "query_format": result.get("query_format"),
                "latency_ms": result.get("latency_ms"),
            }

        total_tests = correct + wrong
        pct = (correct / total_tests * 100) if total_tests else 0
        print(f"\n  SCORE: {correct}/{total_tests} ({pct:.0f}%) correct, {leaked} tool-json-leaked-in-content")

    # ── Summary table ─────────────────────────────────────────────────────────
    print(f"\n\n{'='*70}")
    print("SUMMARY")
    print(f"{'='*70}")
    print(f"{'Prompt':<15} {'Correct':>8} {'Wrong':>8} {'Accuracy':>10} {'Leaked':>8} {'Avg ms':>8}")
    print(f"{'-'*15} {'-'*8} {'-'*8} {'-'*10} {'-'*8} {'-'*8}")

    for prompt_name in PROMPTS:
        prompt_results = [v for k, v in results.items() if k[0] == prompt_name and "correct" in v]
        correct = sum(1 for r in prompt_results if r["correct"])
        wrong = sum(1 for r in prompt_results if not r["correct"])
        leaked = sum(1 for r in prompt_results if r.get("content_has_tool_json"))
        total_tests = correct + wrong
        pct = (correct / total_tests * 100) if total_tests else 0
        avg_ms = sum(r.get("latency_ms", 0) for r in prompt_results) / len(prompt_results) if prompt_results else 0
        print(f"{prompt_name:<15} {correct:>8} {wrong:>8} {pct:>9.0f}% {leaked:>8} {avg_ms:>7.0f}")

    # ── Per-category breakdown for best prompt ────────────────────────────────
    print(f"\n{'='*70}")
    print("PER-CATEGORY BREAKDOWN (all prompts)")
    print(f"{'='*70}")
    categories = sorted(set(q[2] for q in QUERIES))
    print(f"{'Category':<15} ", end="")
    for pn in PROMPTS:
        print(f"{pn:<15} ", end="")
    print()
    print(f"{'-'*15} ", end="")
    for _ in PROMPTS:
        print(f"{'-'*15} ", end="")
    print()

    for cat in categories:
        print(f"{cat:<15} ", end="")
        for prompt_name in PROMPTS:
            cat_results = [
                v for k, v in results.items()
                if k[0] == prompt_name and v.get("category") == cat and "correct" in v
            ]
            correct = sum(1 for r in cat_results if r["correct"])
            total = len(cat_results)
            print(f"{correct}/{total:<13} ", end="")
        print()

    # ── Query format stats ────────────────────────────────────────────────────
    print(f"\n{'='*70}")
    print("TOOL CALL ARGUMENT FORMAT (when model DID search)")
    print(f"{'='*70}")
    for prompt_name in PROMPTS:
        formats = {}
        for k, v in results.items():
            if k[0] == prompt_name and v.get("searched"):
                fmt = v.get("query_format", "unknown")
                formats[fmt] = formats.get(fmt, 0) + 1
        if formats:
            print(f"  {prompt_name}: {dict(formats)}")


if __name__ == "__main__":
    main()
