"""
Krishna Runtime — TITLE route
Conversation-title generation, triggered by the <<KRISHNA:TITLE>> sentinel
that Open WebUI's title-generation prompt template emits. Detection lives in
pipeline.stages.TitleDetectStage; this route only supplies the execution config.

No prototype phrases, no intent patterns, no lock patterns — the only way to
land on TITLE is the sentinel. That keeps it invisible to semantic_v2 and
deterministic scoring so organic queries never collide with it.
"""
from routes.registry import RouteDefinition, RouteRegistry

TITLE_SYSTEM_PROMPT = """You are a chat-title generator. Read the user's message and respond with ONLY a JSON object containing a 3-6 word topic title in Title Case.

Output format (EXACTLY this shape, nothing else):
{"title": "Your Title Here"}

Examples:

User: how does OAuth works
Assistant: {"title": "OAuth Authentication Flow"}

User: what is the weather in surat
Assistant: {"title": "Surat Weather Query"}

User: how to reach delhi from mumbai
Assistant: {"title": "Delhi From Mumbai Travel"}

User: write a python function to reverse a string
Assistant: {"title": "Python String Reversal Function"}

User: help me debug this segfault in C
Assistant: {"title": "C Segfault Debugging"}

User: explain how kubernetes pods communicate
Assistant: {"title": "Kubernetes Pod Communication"}

User: fix NullPointerException in my java code
Assistant: {"title": "Java NullPointerException Fix"}

User: latest news about AI
Assistant: {"title": "AI News Roundup"}

User: what does the word ephemeral mean
Assistant: {"title": "Ephemeral Word Definition"}

User: best restaurants in tokyo
Assistant: {"title": "Tokyo Restaurant Recommendations"}

Bad outputs (NEVER do this):

User: how to reach delhi from mumbai
Bad: {"title": "How To Reach Delhi From Mumbai"}   (verbatim, just title-cased)
Bad: How To Reach Delhi From Mumbai                (missing JSON wrapper)
Bad: Title: Delhi From Mumbai Travel               (not JSON)

Rules:
- Output ONLY a single JSON object: {"title": "..."} — no preamble, no markdown fences, no trailing text.
- The title value must be 3 to 6 words in Title Case.
- NEVER copy the user's message verbatim — always transform it into a topic noun phrase.
- A title is a NOUN PHRASE, never a question or instruction.
- Preserve technical terms exactly (OAuth, Python, NullPointerException, Kubernetes, JavaScript).
- Prefer specific technical phrases over generic ones ("OAuth Token Refresh", not "Authentication Question")."""

TITLE = RouteDefinition(
    name="TITLE",

    intent_patterns=(),
    domain_terms=(),
    context_keywords=frozenset(),
    prototype_phrases=(),
    suppresses={},
    lock_patterns=(),
    structure_signals={},

    model="MODEL_TITLE",
    temperature=0.2,
    system_prompt=TITLE_SYSTEM_PROMPT,
    memory_mode="off",
    think=False,

    timeout_seconds=30.0,
    fallback_model="llama3.2:3b",

    tools=(),
    hallucination_guard=False,
)

RouteRegistry.register(TITLE)
