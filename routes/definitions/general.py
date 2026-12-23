from routes.registry import RouteDefinition, RouteRegistry

GENERAL = RouteDefinition(
    name="GENERAL",

    intent_patterns=(),
    domain_terms=(),
    context_keywords=frozenset(),

    prototype_phrases=(
        "help me understand this concept better",
        "can you explain how photosynthesis works",
        "what do you think about this idea",
        "I need some advice on a difficult decision",
        "tell me something interesting about space",
        "what is the meaning of the word ephemeral",
    ),

    suppresses={"WEATHER": 0.30},

    lock_patterns=(),
    structure_signals={},

    model="MODEL_GENERAL",
    temperature=0.7,
    system_prompt="You are a helpful assistant.",
    memory_mode="standard",
    think=None,

    timeout_seconds=60.0,
    fallback_model="llama3.2:1b",

    tools=(),
    tools_medium_allowed=False,

    hallucination_guard=True,
)

RouteRegistry.register(GENERAL)
