import re
from routes.registry import RouteDefinition, IntentPattern, LockPattern, RouteRegistry

MATH = RouteDefinition(
    name="MATH",

    intent_patterns=(
        IntentPattern(1.0, re.compile(
            r"\b(solve|calculate|compute|evaluate|simplify|integrate|differentiate|"
            r"derive|prove|find|minimize|maximize)\b.{0,60}"
            r"\b(equation|expression|formula|integral|derivative|matrix|polynomial|"
            r"inequality|limit|sum|series|sequence|determinant|eigenvalue|gradient)\b",
            re.IGNORECASE | re.DOTALL,
        )),
        IntentPattern(0.9, re.compile(
            r"\b(what\s+is|find|calculate|compute|evaluate)\b.{0,20}\d+",
            re.IGNORECASE,
        )),
        IntentPattern(0.8, re.compile(
            r"\b(sum|product|quotient|remainder|factorial|square\s+root|"
            r"cube\s+root|nth\s+root|logarithm|log\s+base)\s+(of|for)\b",
            re.IGNORECASE,
        )),
        IntentPattern(0.7, re.compile(
            r"\b(prove|verify|show\s+that|disprove|check)\b.{0,40}"
            r"\b(theorem|lemma|identity|conjecture|inequality|equation)\b",
            re.IGNORECASE | re.DOTALL,
        )),
        IntentPattern(0.9, re.compile(
            r"\bsolve\b.{0,40}\bfor\b",
            re.IGNORECASE | re.DOTALL,
        )),
        IntentPattern(0.9, re.compile(
            r"\b(derivative|integral|limit|gradient)\s+(of|at)\b",
            re.IGNORECASE,
        )),
    ),

    domain_terms=(
        "algebra", "calculus", "geometry", "trigonometry", "statistics",
        "probability", "arithmetic", "number theory", "topology", "analysis",
        "linear algebra", "discrete math", "combinatorics",
        "theorem", "lemma", "proof", "formula", "equation", "expression",
        "derivative", "integral", "limit", "series", "sequence",
        "matrix", "vector", "tensor", "polynomial", "prime", "factorial",
        "logarithm", "exponential", "sine", "cosine", "tangent",
        "pi", "euler", "fibonacci", "eigenvalue", "eigenvector",
        "permutation", "combination", "graph theory", "set theory",
        "complex number", "imaginary", "modular arithmetic",
    ),

    context_keywords=frozenset({
        "equation", "calculate", "compute", "solve", "math", "formula",
        "integral", "derivative", "algebra", "matrix", "theorem", "proof",
        "factorial", "polynomial", "limit", "series", "prime",
    }),

    prototype_phrases=(
        "solve this quadratic equation for x",
        "calculate the definite integral from 0 to 1",
        "what is the factorial of 12",
        "prove that the square root of 2 is irrational",
        "compute the eigenvalues of a 3x3 matrix",
        "find the sum of the first 100 natural numbers",
    ),

    suppresses={"CREATIVE": 0.50, "SEARCH": 0.20, "GENERAL": 0.30},

    lock_patterns=(
        LockPattern("bare_arithmetic",
            re.compile(r"^(?=.*\d)[\d\s\+\-\*\/\^\(\)\.\,\%\=\?]+$")),
    ),

    structure_signals={"has_math_expr": 0.9},

    model="MODEL_MATH",
    temperature=0.0,
    system_prompt=(
        "You are a precise mathematical assistant. "
        "Show step-by-step reasoning for every non-trivial result. "
        "Never guess numerical results — if uncertain, state it explicitly."
    ),
    memory_mode="standard",
    think=None,

    timeout_seconds=60.0,
    fallback_model="llama3.2:3b",

    tools=(),
    hallucination_guard=False,
)

RouteRegistry.register(MATH)
