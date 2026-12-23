import re
from routes.registry import RouteDefinition, IntentPattern, RouteRegistry, WEB_SEARCH_TOOL

SEARCH = RouteDefinition(
    name="SEARCH",

    intent_patterns=(
        IntentPattern(1.0, re.compile(
            r"\b(latest|current|recent|breaking|upcoming)\b.{0,40}"
            r"\b(news|update|development|release|version|announcement|event)\b",
            re.IGNORECASE | re.DOTALL,
        )),
        IntentPattern(0.9, re.compile(
            r"\b(what\s+happened|what.?s\s+(happening|new|going\s+on|changed))\b",
            re.IGNORECASE,
        )),
        IntentPattern(0.8, re.compile(
            r"\b(who\s+is|what\s+is|where\s+is)\b.{0,40}"
            r"\b(currently|today|now|in\s+202[3-9])\b",
            re.IGNORECASE,
        )),
        IntentPattern(0.7, re.compile(
            r"\b(find(?:\s+me)?|look\s+up|search\s+for|get\s+me)\b.{0,40}"
            r"\b(info|information|data|articles?|page|link|source|"
            r"papers?|research|blog|tutorial|resource|docs?|documentation|"
            r"repo|repository|example|reference)\b",
            re.IGNORECASE | re.DOTALL,
        )),
    ),

    domain_terms=(
        "news", "latest", "current events", "today", "yesterday", "this week",
        "update", "release notes", "announcement", "report",
        "trending", "viral", "breaking news", "live",
        "price", "stock", "market", "election", "government",
        "wikipedia", "article", "source", "reference",
        "flight", "flights", "travel", "trip", "hotel", "restaurant", "best places",
        "recommend", "recommendation", "top 10", "reviews",
    ),

    context_keywords=frozenset({
        "search", "latest", "news", "current", "find", "look up",
        "recent", "update", "who is", "what is", "breaking",
    }),

    prototype_phrases=(
        "what happened in the tech news this week",
        "latest research findings on large language models",
        "who won the Formula 1 championship last season",
        "find recent articles about renewable energy policy",
        "what is the current price of Bitcoin",
        "look up the latest version of this open source library",
        "find me flights from bangalore to delhi",
        "best restaurants in downtown Chicago",
        "recommend a good hotel in Paris",
        "top tourist places to visit in Japan",
    ),

    suppresses={"CODING": 0.30, "MATH": 0.30, "CREATIVE": 0.20, "WEATHER": 0.40},

    lock_patterns=(),
    structure_signals={},

    model="MODEL_SEARCH",
    temperature=0.3,
    system_prompt=None,
    memory_mode="off",
    think=None,

    tools=(WEB_SEARCH_TOOL,),
    tools_medium_allowed=True,

    timeout_seconds=60.0,
    fallback_model="llama3.2:3b",

    hallucination_guard=False,
)

RouteRegistry.register(SEARCH)
