import re
from routes.registry import RouteDefinition, IntentPattern, RouteRegistry

REASONING = RouteDefinition(
    name="REASONING",

    intent_patterns=(
        IntentPattern(1.0, re.compile(
            r"\b(compare|contrast|evaluate|analyse|analyze|assess|weigh)\b.{0,50}"
            r"\b(vs\.?|versus|against|and|or)\b",
            re.IGNORECASE | re.DOTALL,
        )),
        IntentPattern(1.0, re.compile(
            r"\b(?:what\s+are|list|explain|discuss|analyze|compare|evaluate|consider)\b"
            r".{0,60}"
            r"\b(?:pros?\s+and\s+cons?|advantages?\s+and\s+disadvantages?|"
            r"trade.?offs?|strengths?\s+and\s+weaknesses?)\b",
            re.IGNORECASE | re.DOTALL,
        )),
        IntentPattern(0.6, re.compile(
            r"\b(?:pros?\s+and\s+cons?|advantages?\s+and\s+disadvantages?|"
            r"trade.?offs?|strengths?\s+and\s+weaknesses?)\b"
            r".{0,30}\b(?:of|between|for)\b",
            re.IGNORECASE | re.DOTALL,
        )),
        IntentPattern(0.9, re.compile(
            r"\b(should\s+i|is\s+it\s+better\s+to)\b.{0,50}"
            r"\b(use|choose|pick|migrate|switch|adopt|implement|build|deploy|"
            r"go\s+with|stick\s+with|invest\s+in|prioritize|rewrite|refactor|"
            r"upgrade|replace|move\s+to|transition)\b",
            re.IGNORECASE | re.DOTALL,
        )),
        IntentPattern(0.8, re.compile(
            r"\bwhich\s+(one\s+)?(is|would\s+be)\s+(better|best|worse|preferred|recommended|"
            r"more\s+suitable|more\s+efficient)\b",
            re.IGNORECASE,
        )),
        IntentPattern(0.8, re.compile(
            r"\bis\b.{0,40}\b(better|worse|faster|slower|more|less)\s+(than|compared\s+to)\b",
            re.IGNORECASE | re.DOTALL,
        )),
        IntentPattern(0.8, re.compile(
            r"\b(design|architect|plan|structure)\b.{0,40}"
            r"\b(system|service|database|infrastructure|solution|architecture|platform|pipeline)\b",
            re.IGNORECASE | re.DOTALL,
        )),
        IntentPattern(0.7, re.compile(
            r"\b(explain\s+why|reasons?\s+(why|for|behind)|"
            r"what\s+are\s+the\s+implications?|justify|argue|hypothesis)\b",
            re.IGNORECASE,
        )),
        IntentPattern(0.6, re.compile(
            r"\b(in\s+depth|deep\s+dive|comprehensive|thorough|detailed)\b.{0,30}"
            r"\b(analysis|explanation|overview|breakdown|review|comparison)\b",
            re.IGNORECASE | re.DOTALL,
        )),
    ),

    domain_terms=(
        "architecture", "design pattern", "microservices", "monolith",
        "scalability", "reliability", "availability", "performance",
        "tradeoff", "trade-off", "strategy", "planning", "decision",
        "hypothesis", "theory", "evidence", "argument", "implication",
        "research", "study", "literature", "paper", "survey",
        "pros", "cons", "advantages", "disadvantages", "benefits", "drawbacks",
        "long-term", "short-term", "sustainable", "viable", "optimal",
        "distributed", "system design", "cap theorem", "acid", "base",
    ),

    context_keywords=frozenset({
        "compare", "analyze", "evaluate", "tradeoff", "trade-off",
        "pros", "cons", "should", "decision", "architecture", "design",
        "versus", "vs", "better", "advantages", "disadvantages",
    }),

    prototype_phrases=(
        "compare the pros and cons of microservices versus a monolith",
        "is PostgreSQL better than MySQL for analytical workloads",
        "analyze the long-term tradeoffs of technical debt",
        "should I adopt GraphQL or stick with REST for this project",
        "explain why eventual consistency is hard to reason about",
        "design a scalable notification system for millions of users",
    ),

    suppresses={"WEATHER": 0.60, "SEARCH": 0.30, "CREATIVE": 0.10},

    lock_patterns=(),
    structure_signals={},

    model="MODEL_REASONING",
    model_high="MODEL_REASONING_ADVANCED",
    temperature=0.4,
    system_prompt=(
        "You are an analytical expert. "
        "Structure your reasoning clearly with explicit sections. "
        "Compare trade-offs directly. Acknowledge uncertainty honestly."
    ),
    memory_mode="extended",
    think=True,

    timeout_seconds=180.0,
    fallback_model="MODEL_REASONING",

    tools=(),
    hallucination_guard=True,
)

RouteRegistry.register(REASONING)
