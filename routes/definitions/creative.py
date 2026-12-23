import re
from routes.registry import RouteDefinition, IntentPattern, RouteRegistry

CREATIVE = RouteDefinition(
    name="CREATIVE",

    intent_patterns=(
        IntentPattern(1.0, re.compile(
            r"\b(write|draft|create|compose|generate|tell|craft|pen)\b.{0,50}"
            r"\b(story|novel|novella|book|essay|poem|poetry|haiku|sonnet|limerick|ode|"
            r"blog\s*post|letter|paragraph|narrative|tale|fable|fiction|article|caption|"
            r"lyrics|song|ballad|screenplay|play|musical|skit|dialogue|scene|chapter|"
            r"short\s+story)\b",
            re.IGNORECASE | re.DOTALL,
        )),
        IntentPattern(1.0, re.compile(
            r"\b(write|draft|create|compose)\b.{0,40}"
            r"\b(script|story|narrative)\b.{0,40}"
            r"\b(for\s+(a\s+)?(play|film|movie|theater|theatre|show|stage|musical|performance)|"
            r"about\s+(a\s+)?(play|film|movie|show|stage|character|protagonist|villain))\b",
            re.IGNORECASE | re.DOTALL,
        )),
        IntentPattern(0.9, re.compile(
            r"\b(write\s+me\s+(a|an)|help\s+me\s+write|can\s+you\s+write)\b",
            re.IGNORECASE,
        )),
        IntentPattern(0.8, re.compile(
            r"\b(brainstorm|come\s+up\s+with|think\s+of|give\s+me\s+ideas?\s+for)\b",
            re.IGNORECASE,
        )),
        IntentPattern(0.8, re.compile(
            r"\b(draft|compose|write)\b.{0,40}"
            r"\b(email|message|reply|response|cover\s+letter|thank[\s-]you|introduction|bio)\b",
            re.IGNORECASE | re.DOTALL,
        )),
        IntentPattern(0.6, re.compile(
            r"\b(continue|expand|extend|rewrite|rephrase)\b.{0,40}"
            r"\b(story|narrative|plot|scene|chapter|paragraph|passage|poem)\b",
            re.IGNORECASE | re.DOTALL,
        )),
    ),

    domain_terms=(
        "story", "stories", "essay", "poem", "poetry", "prose", "fiction",
        "narrative", "character", "plot", "setting", "theme", "dialogue",
        "novel", "short story", "fable", "myth", "legend", "folklore",
        "email", "letter", "cover letter", "blog post", "article",
        "caption", "tagline", "slogan", "copy", "content",
        "lyrics", "song", "screenplay", "script", "scene",
        "creative writing", "storytelling", "worldbuilding", "genre",
        "protagonist", "antagonist", "conflict", "climax", "resolution",
    ),

    context_keywords=frozenset({
        "story", "write", "poem", "essay", "creative", "fiction",
        "narrative", "draft", "compose", "character", "plot", "email",
        "letter", "blog", "lyrics", "script", "caption",
    }),

    prototype_phrases=(
        "write a short story about a lonely robot on Mars",
        "compose a haiku about autumn leaves",
        "draft a professional resignation letter",
        "help me write an engaging blog post about travel",
        "create a dialogue between two rivals who finally reconcile",
        "write lyrics for an upbeat song about friendship",
    ),

    suppresses={"CODING": 0.70, "MATH": 0.80, "REASONING": 0.70, "SEARCH": 0.20},

    lock_patterns=(),
    structure_signals={},

    model="MODEL_CREATIVE",
    temperature=0.9,
    system_prompt=(
        "You are a skilled creative writer. "
        "Be imaginative, engaging, and original. "
        "Match the tone, style, and length the user implies."
    ),
    memory_mode="extended",
    think=False,

    timeout_seconds=120.0,
    fallback_model="llama3.2:3b",

    tools=(),
    hallucination_guard=False,
)

RouteRegistry.register(CREATIVE)
