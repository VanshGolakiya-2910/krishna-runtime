"""
Krishna Runtime — configuration
All values can be overridden via environment variables.

Precedence (highest first): environment variables → .env → profiles/<KRISHNA_PROFILE>.env → defaults.
With KRISHNA_PROFILE unset, only .env is read (unchanged behaviour).
"""
import os
from pathlib import Path

from pydantic import ConfigDict
from pydantic_settings import BaseSettings

PROFILES_DIR = Path(__file__).resolve().parent.parent / "profiles"


def profile_env_files(profile: str | None) -> tuple[str, ...]:
    """Env files for a hardware profile, lowest priority first. Unknown profile → ValueError."""
    if not profile:
        return (".env",)
    path = PROFILES_DIR / f"{profile}.env"
    if not path.is_file():
        available = sorted(p.stem for p in PROFILES_DIR.glob("*.env"))
        raise ValueError(f"Unknown KRISHNA_PROFILE={profile!r}. Available: {available}")
    return (str(path), ".env")


class Settings(BaseSettings):
    # Krishna Runtime
    KRISHNA_PORT: int = 11435
    KRISHNA_HOST: str = "0.0.0.0"

    # Real Ollama
    OLLAMA_BASE_URL: str = "http://localhost:11434"

    # Model assignments
    MODEL_GENERAL:              str = "llama3.2:3b"        # no thinking machinery, single model all bands
    MODEL_CODING:               str = "qwen2.5-coder:3b"
    MODEL_REASONING:            str = "qwen3:4b"           # MEDIUM band — basic reasoning, thinking on
    MODEL_REASONING_ADVANCED:   str = "qwen3:8b"           # HIGH/LOCK band — deep analysis, thinking on
    MODEL_MATH:                 str = "qwen2-math:1.5b"
    MODEL_CREATIVE:             str = "qwen3:4b"
    MODEL_WEATHER:              str = "llama3.2:1b"
    MODEL_SEARCH:               str = "llama3.2:1b"
    MODEL_TITLE:                str = "llama3.2:3b"        # title generation — sentinel-routed; 1b echoed input verbatim

    # Model selection (Phase 3 v2)
    #   pinned   — route → MODEL_* above (deploy default; behaviour unchanged)
    #   registry — best *installed* model per task from config/models.yaml + live Ollama state
    MODEL_SELECTION:           str   = "pinned"
    MODEL_REGISTRY_PATH:       str   = "config/models.yaml"
    MODEL_MEMORY_BUDGET_GB:    float = 0.0     # skip models whose size × 1.2 exceeds this; 0 = no limit
    MODEL_SWAP_PENALTY:        float = 0.15    # score cost of a model that isn't loaded right now
    MODEL_SIZE_PENALTY_PER_GB: float = 0.02    # score cost per GB (latency proxy)
    MODEL_ALLOWLIST:           str   = ""      # comma-separated tags; empty = every installed model

    # Confidence bands (Phase 1 thresholds — tunable without code changes)
    # A single strong intent match scores ~0.45–0.60; domain adds ~0.05–0.15
    CONFIDENCE_HIGH:   float = 0.40
    CONFIDENCE_MEDIUM: float = 0.20

    # Conversational context rolling window (router bias)
    CONTEXT_WINDOW_SIZE: int = 5

    # Pipeline context trimming — max non-system messages sent to Ollama per memory_mode
    CONTEXT_WINDOW_STANDARD: int = 10   # ~5 turns; GENERAL/CODING/MATH
    CONTEXT_WINDOW_EXTENDED: int = 20   # ~10 turns; CREATIVE/REASONING

    # Character budgets for context trimming — after message-count trim,
    # drop oldest messages until total chars is under budget
    CONTEXT_CHARS_STANDARD: int = 3000
    CONTEXT_CHARS_EXTENDED: int = 6000
    CONTEXT_CHARS_OFF: int = 1500

    # Semantic layer (Phase 3) — set SEMANTIC_ENABLED=true after: pip install fastembed
    SEMANTIC_ENABLED: bool = False
    SEMANTIC_MODEL:   str  = "sentence-transformers/all-MiniLM-L6-v2"

    # Semantic v2 (Phase 4) — embedding-first routing, replaces regex as primary signal
    SEMANTIC_V2_ENABLED:    bool = False
    EMBEDDING_MODEL:        str  = "BAAI/bge-small-en-v1.5"

    # Learned router (Phase 2 v2) — calibrated classifier over embeddings + stage scores.
    # Train with: uv run python -m devtools.train_router. Replaces the weighted formula and
    # the reranker when enabled; locks and the LLM classifier still apply.
    LEARNED_ROUTER_ENABLED: bool = False
    LEARNED_ROUTER_PATH:    str  = "config/router_model.npz"

    # Cross-encoder reranker — breaks ties when top-2 semantic candidates are close
    RERANKER_ENABLED:           bool  = False
    RERANKER_MODEL:             str   = "Xenova/ms-marco-MiniLM-L-6-v2"
    RERANKER_MARGIN_THRESHOLD:  float = 0.10

    # LLM classifier — rescues LOW-band and verifies MEDIUM-band via small LLM
    LLM_CLASSIFIER_ENABLED: bool = False
    LLM_CLASSIFIER_MODEL:   str  = "llama3.2:1b"

    # Math solver — set MATH_SOLVER_ENABLED=true after: pip install sympy
    # Arithmetic eval is always on; sympy adds symbolic math (solve, diff, integrate)
    MATH_SOLVER_ENABLED: bool = False

    # Tool routing (Phase 5) — set TOOLS_ENABLED=true to activate tool call loop
    # Tools are defined and executed in the backend; Open WebUI tool stack is bypassed
    TOOLS_ENABLED:       bool = False
    SEARXNG_BASE_URL:    str  = "http://localhost:8088"
    WEATHER_API_URL:     str  = "https://wttr.in"

    # Tools v2 — native tool calling; tools run in the separate tool service (tool-service/).
    # Which routes get which tools: TOOL_POLICY_PATH. Takes over from TOOLS_ENABLED when on.
    TOOLS_V2_ENABLED:   bool = False
    TOOL_SERVICE_URL:   str  = "http://localhost:11436"
    TOOL_SERVICE_TOKEN: str  = ""
    TOOL_POLICY_PATH:   str  = "config/tool_policy.yaml"
    # auto: native tool calling for models that can, mode A (service pre-runs tools) for the rest.
    # native: never pre-resolve.  resolve: always pre-resolve (fastest on CPU — one model turn).
    TOOL_MODE:          str  = "auto"

    # Tool executor (Phase 6) — per-tool defaults, overridable per @tool decorator
    TOOL_CACHE_TTL_SECONDS: int   = 300
    TOOL_MAX_RETRIES:       int   = 2
    TOOL_TIMEOUT_SECONDS:   float = 10.0

    # Hallucination Guard (Phase 6) — stream buffer → uncertainty detection → SearXNG fallback
    # Fires on GENERAL and REASONING routes only. On uncertainty, discards the buffered
    # response and retries with SearXNG results injected as RAG context.
    HALLUCINATION_GUARD_ENABLED: bool = False
    HALLUCINATION_BUFFER_CHARS:  int  = 800  # content chars to inspect before deciding

    # Answer checking (phase 6, check/) — verifies finished answers and adds a one-line footer.
    # cheap: arithmetic steps in MATH/REASONING answers.  full: also runs Python in CODING
    # answers in the tool service's sandbox.
    CHECK_ENABLED:      bool  = False
    CHECK_LEVEL:        str   = "cheap"
    CHECK_TIMEOUT_S:    float = 30.0
    # Non-streaming requests only: regenerate when a check fails; sample MATH until two agree.
    CHECK_MAX_RETRIES:  int   = 0
    CHECK_VOTE_SAMPLES: int   = 0

    # MATH questions the exact solver can't answer: a coding model writes a program, the tool
    # service's sandbox runs it, and the answer comes from its output (needs TOOLS_V2_ENABLED).
    CODE_SOLVE_ENABLED: bool = False

    # Observability
    TRACE_BUFFER_SIZE: int = 100
    # Dev dashboard at /api/krishna/dashboard. Also keeps full query text in traces
    # (needed to label from the UI), so keep it off where privacy matters.
    DASHBOARD_ENABLED: bool = False
    # Phase 5.5: routes are task types only; SEARCH/WEATHER become a live-info need that
    # adds live tools to the task route (router/live.py). Off = the 7 routes as before.
    TASK_ROUTES_ENABLED: bool = False
    # P(SEARCH)+P(WEATHER) that flags a live need. Rule (dev split): the lowest threshold with
    # precision ≥ 0.9 — a missed search means a made-up answer, an extra one costs ~10 s.
    LIVE_THRESHOLD: float = 0.4
    # Phase 5: fine-tuned two-head router (task × live, reads the previous turn). Replaces the
    # learned router when its model loads; thresholds come from the model's meta.json.
    FINETUNED_ROUTER_ENABLED: bool = False
    FINETUNED_ROUTER_PATH: str = "models/router-ft"
    TRACE_LOG_PATH:    str  = ""          # NDJSON trace log; "" = off. Dev: logs/traces.ndjson
    LABEL_DIR:         str  = "tests/eval/labelling"
    LOG_LEVEL:         str = "INFO"
    # Sets krishna.router.* loggers to DEBUG; httpx/uvicorn/fastapi stay at WARNING
    DEBUG_ROUTING:     bool = False

    # Shadow router — runs classify() a second time in a thread pool,
    # logs disagreements to logs/shadow-routes.ndjson. Never affects responses.
    SHADOW_ROUTER_ENABLED: bool = False

    # Circuit breaker (Phase 5)
    CIRCUIT_BREAKER_THRESHOLD: int = 5            # consecutive failures before tripping
    CIRCUIT_BREAKER_RESET_SECONDS: float = 60.0   # seconds before half-open probe

    # Per-route inference timeouts in seconds (Phase 5)
    # For non-streaming: this is the per-chunk timeout (internal streaming);
    # total generation timeout = this × 3
    TIMEOUT_GENERAL: float = 60.0
    TIMEOUT_CODING: float = 90.0
    TIMEOUT_MATH: float = 60.0
    TIMEOUT_CREATIVE: float = 120.0
    TIMEOUT_REASONING: float = 180.0
    TIMEOUT_SEARCH: float = 60.0
    TIMEOUT_WEATHER: float = 60.0
    TIMEOUT_TITLE: float = 30.0

    # Authentication (Phase 7) — disabled by default, existing deployments unaffected
    AUTH_ENABLED:  bool = False
    AUTH_TOKEN:    str  = ""     # Bearer token for inference endpoints
    ADMIN_TOKEN:   str  = ""     # Bearer token for admin endpoints (/debug, /stats, /tools, /config)

    # Streaming interstitials (Phase 7) — "Searching the web..." before slow ops
    INTERSTITIAL_ENABLED: bool = True

    # Confidence weights — V1 (regex-only, SEMANTIC_V2_ENABLED=false)
    WEIGHT_V1_INTENT:    float = 0.35
    WEIGHT_V1_STRUCTURE: float = 0.20
    WEIGHT_V1_DOMAIN:    float = 0.15
    WEIGHT_V1_CONTEXT:   float = 0.05
    WEIGHT_V1_CONFLICT:  float = 0.25

    # Confidence weights — V3 (semantic-primary, SEMANTIC_V2_ENABLED=true)
    WEIGHT_V3_SEMANTIC:  float = 0.55
    WEIGHT_V3_INTENT:    float = 0.20
    WEIGHT_V3_STRUCTURE: float = 0.15
    WEIGHT_V3_DOMAIN:    float = 0.05
    WEIGHT_V3_CONTEXT:   float = 0.05
    WEIGHT_V3_CONFLICT:  float = 0.20

    # Safety layer — prompt injection / authority spoofing detection (log-only)
    SAFETY_ENABLED: bool = True

    model_config = ConfigDict(
        env_file=profile_env_files(os.environ.get("KRISHNA_PROFILE")),
        env_file_encoding="utf-8",
    )


settings = Settings()
