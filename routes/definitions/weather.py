import re
from routes.registry import RouteDefinition, IntentPattern, RouteRegistry, GET_WEATHER_TOOL

WEATHER = RouteDefinition(
    name="WEATHER",

    intent_patterns=(
        IntentPattern(1.0, re.compile(
            r"\b(weather|forecast|rain|snow|sunny|cloudy|humidity|wind(\s+speed)?)\b.{0,40}"
            r"\b(in|at|for|today|tomorrow|this\s+week|weekend|"
            r"monday|tuesday|wednesday|thursday|friday|saturday|sunday)\b",
            re.IGNORECASE | re.DOTALL,
        )),
        IntentPattern(0.9, re.compile(
            r"\b(will\s+it|is\s+it\s+going\s+to)\b.{0,30}"
            r"\b(rain|snow|be\s+sunny|be\s+cloudy|be\s+hot|be\s+cold|storm)\b",
            re.IGNORECASE,
        )),
        IntentPattern(0.9, re.compile(
            r"\b(what.?s\s+the\s+weather|what\s+is\s+the\s+weather|"
            r"weather\s+forecast|check\s+the\s+weather)\b",
            re.IGNORECASE,
        )),
        IntentPattern(0.9, re.compile(
            r"\b(what.?s\s+the\s+temperature|what\s+is\s+the\s+temperature|"
            r"how\s+(hot|cold|warm|chilly)\s+is\s+it)\b.{0,30}"
            r"\b(in|outside|out\s+there|right\s+now|today|tomorrow)\b",
            re.IGNORECASE | re.DOTALL,
        )),
        IntentPattern(0.8, re.compile(
            r"\b(should\s+i\s+bring|do\s+i\s+need|will\s+i\s+need)\b.{0,30}"
            r"\b(umbrella|jacket|coat|sunscreen|raincoat|boots)\b",
            re.IGNORECASE | re.DOTALL,
        )),
        IntentPattern(0.8, re.compile(
            r"\b(storm|hurricane|tornado|typhoon|blizzard|cyclone)\b.{0,30}"
            r"\b(warning|watch|advisory|alert|expected|coming|heading|for)\b",
            re.IGNORECASE | re.DOTALL,
        )),
    ),

    domain_terms=(
        "weather", "forecast", "rain", "rainfall", "snow", "snowfall", "sunshine",
        "cloudy", "sunny", "windy", "humidity", "barometric", "storm", "thunderstorm",
        "heatwave", "blizzard", "tornado", "hurricane", "typhoon", "drizzle",
        "umbrella", "raincoat", "celsius", "fahrenheit",
    ),

    context_keywords=frozenset({
        "weather", "rain", "temperature", "forecast", "sunny", "cloudy",
        "humidity", "umbrella", "snow", "hot", "cold",
    }),

    prototype_phrases=(
        "what is the weather forecast for today",
        "will it rain tomorrow morning",
        "should I bring an umbrella this weekend",
        "what is the temperature outside right now",
        "is it going to snow next week",
        "weather conditions for outdoor hiking this afternoon",
        "how hot will it be today",
        "current humidity and wind speed",
    ),

    suppresses={"CODING": 0.80, "MATH": 0.80, "REASONING": 0.50, "CREATIVE": 0.60},

    lock_patterns=(),
    structure_signals={},

    model="MODEL_WEATHER",
    temperature=0.3,
    system_prompt=None,
    memory_mode="off",
    think=None,

    tools=(GET_WEATHER_TOOL,),

    timeout_seconds=60.0,
    fallback_model="llama3.2:3b",

    hallucination_guard=False,
)

RouteRegistry.register(WEATHER)
