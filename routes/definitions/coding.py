import re
from routes.registry import (
    RouteDefinition, IntentPattern, LockPattern, RouteRegistry,
)

CODING = RouteDefinition(
    name="CODING",

    intent_patterns=(
        IntentPattern(1.0, re.compile(
            r"\b(write|create|generate|build|implement|make)\b.{0,50}"
            r"\b(function|method|class|script|api|endpoint|module|query|"
            r"program|test|regex|snippet|component|hook|middleware|service|cli)\b",
            re.IGNORECASE | re.DOTALL,
        )),
        IntentPattern(1.0, re.compile(
            r"\b(fix|debug|refactor|optimize|rewrite|patch|resolve|troubleshoot)\b.{0,50}"
            r"\b(code|function|script|error|bug|issue|crash|exception|warning|loop|logic|leak|"
            r"query|sql|migration|schema|test|pipeline)\b",
            re.IGNORECASE | re.DOTALL,
        )),
        IntentPattern(0.8, re.compile(
            r"\b(how\s+(do\s+i|to)|can\s+(i|you))\b.{0,60}"
            r"\b(code|implement|build|create|write|parse|serialize|deserialize|"
            r"connect|authenticate|authorize|deploy|configure)\b",
            re.IGNORECASE | re.DOTALL,
        )),
        IntentPattern(0.7, re.compile(
            r"\b(deploy|containerize|dockerize|set\s+up|configure|install)\b.{0,50}"
            r"\b(server|service|app|application|container|environment|pipeline|ci|cd|cluster)\b",
            re.IGNORECASE | re.DOTALL,
        )),
        IntentPattern(0.6, re.compile(
            r"\b(explain|what\s+does|walk\s+me\s+through)\b.{0,40}"
            r"\b(this\s+code|this\s+function|this\s+class|this\s+method|"
            r"this\s+regex|this\s+query|this\s+script)\b",
            re.IGNORECASE | re.DOTALL,
        )),
        IntentPattern(0.8, re.compile(
            r"\b(i\s+need|i\s+want|need\s+a|want\s+a|give\s+me\s+a|looking\s+for\s+a|build\s+me\s+a)\b"
            r".{0,60}"
            r"\b(python|javascript|typescript|java|rust|golang|go|bash|shell|"
            r"script|program|utility|tool|function|api|service|app|module|"
            r"snippet|query|endpoint|webhook|cli|bot)\b",
            re.IGNORECASE | re.DOTALL,
        )),
        IntentPattern(0.8, re.compile(
            r"\b(add|enable|integrate|hook\s+up)\b.{0,50}"
            r"\b(auth(?:entication|orization)?|oauth|jwt|token|session|"
            r"cache|caching|rate.?limit|middleware|logging|monitoring|metrics|"
            r"pagination|validation|encrypt(?:ion)?|ssl|tls|cors|csrf|"
            r"webhook|websocket)\b",
            re.IGNORECASE | re.DOTALL,
        )),
        IntentPattern(0.7, re.compile(
            r"\b(cache|log|monitor|profile|index|compress|paginate|throttle|batch)\b"
            r".{0,40}"
            r"\b(responses?|requests?|queries|results?|outputs?|endpoints?|api|"
            r"functions?|calls?|messages?|data|events?)\b",
            re.IGNORECASE | re.DOTALL,
        )),
    ),

    domain_terms=(
        "python", "javascript", "typescript", "java", "rust", "golang", "go",
        "c++", "cpp", "c#", "bash", "shell", "html", "css", "scss",
        "react", "vue", "angular", "svelte", "next", "nuxt", "node", "nodejs",
        "django", "flask", "fastapi", "spring", "rails", "laravel", "express",
        "docker", "kubernetes", "k8s", "container", "nginx", "apache", "redis",
        "git", "github", "gitlab", "bitbucket", "ci", "cd", "github actions",
        "npm", "pip", "yarn", "cargo", "maven", "gradle", "poetry",
        "rest", "graphql", "grpc", "websocket", "webhook", "oauth", "jwt",
        "postgresql", "mysql", "mongodb", "sqlite", "cassandra", "dynamodb",
        "variable", "function", "class", "method", "loop", "array", "object",
        "library", "package", "module", "import", "dependency", "framework",
        "terminal", "cli", "command line", "server", "backend", "frontend",
        "bug", "error", "exception", "traceback", "stacktrace", "breakpoint",
        "algorithm", "recursion", "async", "await", "thread", "coroutine",
        "linter", "formatter", "type hint", "interface", "generics",
    ),

    context_keywords=frozenset({
        "code", "function", "script", "python", "javascript", "typescript",
        "api", "debug", "error", "bug", "git", "docker", "class", "test",
        "deploy", "server", "database", "sql", "rust", "golang", "npm",
        "endpoint", "backend", "frontend", "exception", "refactor",
    }),

    prototype_phrases=(
        "write a Python function to validate email addresses",
        "fix the NullPointerException in my Java code",
        "implement a REST API endpoint with FastAPI",
        "debug why my async function is not awaiting correctly",
        "how do I connect to PostgreSQL from Node.js",
        "refactor this class to use dependency injection",
    ),

    suppresses={"CREATIVE": 0.20, "WEATHER": 0.60, "SEARCH": 0.30},

    lock_patterns=(
        LockPattern("python_traceback",
            re.compile(r"traceback \(most recent call last\)\s*:", re.IGNORECASE)),
        LockPattern("js_stack_trace",
            re.compile(r"\bat (?:async\s+)?[\w<>\.]+\s+\([^)]+:\d+:\d+\)")),
        LockPattern("fenced_code_block",
            re.compile(r"```[\s\S]+?```")),
        LockPattern("sql_dml",
            re.compile(
                r"\b("
                r"SELECT\s+[\w\*\,\(\)\s\.]+FROM\s+\w+"
                r"|INSERT\s+INTO\s+\w+"
                r"|CREATE\s+TABLE\s+\w+"
                r"|UPDATE\s+\w+\s+SET\s+\w+"
                r"|DELETE\s+FROM\s+\w+"
                r")\b",
                re.IGNORECASE,
            )),
        LockPattern("shell_prompt",
            re.compile(
                r"(^\$\s+\w|^\#\s+(?:sudo|apt|apt-get|pip\d?|npm|yarn|git|docker|kubectl|systemctl)\s+\w)",
                re.MULTILINE | re.IGNORECASE,
            )),
    ),

    structure_signals={"has_code_block": 0.9, "has_traceback": 1.0, "has_sql": 0.8, "has_url": 0.2},

    model="MODEL_CODING",
    temperature=0.2,
    system_prompt=(
        "You are an expert software engineer. "
        "Be precise and concise. Write correct, working code. "
        "Explain only when the user explicitly asks for explanation."
    ),
    memory_mode="standard",
    think=None,

    timeout_seconds=90.0,
    fallback_model="llama3.2:3b",

    tools=(),
    hallucination_guard=False,
)

RouteRegistry.register(CODING)
