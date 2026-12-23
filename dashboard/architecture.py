"""Architecture page data: what the runtime is made of, read live from the code where possible.

Structure that can be read from code is read from code: the pipeline stage order
(pipeline.stages.STAGES), the routes (RouteRegistry), the feature flags (Settings). The
descriptions below are the only hand-written part. tests/test_dashboard.py fails when a
stage or flag named here no longer exists, or a pipeline stage has no description, so
the page can't drift silently: add a new stage → add its entry here.
"""
from __future__ import annotations

import os

from config.settings import settings

# ── pipeline stages (keyed by class name; order comes from STAGES) ──────────────
PIPELINE: dict[str, dict] = {
    "SafetyStage": {
        "title": "Safety", "module": "safety/", "kind": "always",
        "what": "Prompt-injection and abuse heuristics. A single detection is only logged; an IP with 5 detections in 5 minutes gets a 429.",
        "fires": "every request", "flags": ["SAFETY_ENABLED"],
    },
    "TitleDetectStage": {
        "title": "Title detect", "module": "pipeline/stages.py", "kind": "short-circuit",
        "what": "Open WebUI title-generation requests (the <<KRISHNA:TITLE>> sentinel) get the TITLE plan and skip the router.",
        "fires": "message starts with the title sentinel", "flags": [],
    },
    "ManualOverrideStage": {
        "title": "Manual override", "module": "pipeline/stages.py", "kind": "short-circuit",
        "what": "The user picked the model: the krishna_model body field or a /model:tag prefix. Builds an OVERRIDE plan (LOCK band) and skips the router.",
        "fires": "krishna_model field or /model: prefix", "flags": [],
    },
    "ClassifyStage": {
        "title": "Classify (router)", "module": "router/router.py → classify()", "kind": "conditional",
        "what": "Runs the router pipeline (expand it below) and returns an ExecutionPlan: route, band, model, temperature, system prompt, memory mode, live-info need.",
        "fires": "no plan yet (not a title or override)", "flags": [], "router": True,
    },
    "ModelSwapStage": {
        "title": "Model swap", "module": "pipeline/stages.py · pipeline/model_select.py", "kind": "always",
        "what": "Writes the plan's model into the request. Registry mode ranks the installed models for the task (strength, loaded or not, size, memory budget) and sets the fallback chain; it also decides Ollama's top-level think.",
        "fires": "every request", "flags": ["MODEL_SELECTION"],
    },
    "ToolRouterStage": {
        "title": "Tool router", "module": "pipeline/stages.py · config/tool_policy.yaml", "kind": "always",
        "what": "Attaches the tools the route (and its live-info need) is offered. Tools v2 reads config/tool_policy.yaml; legacy reads the route definition.",
        "fires": "every request (no tools when none apply)", "flags": ["TOOLS_V2_ENABLED", "TOOLS_ENABLED", "TOOL_MODE"],
        "any": True,    # v2 and legacy are alternatives: either one on = tools on
    },
    "MathSolverStage": {
        "title": "Math solver", "module": "pipeline/math_solver.py", "kind": "conditional",
        "what": "Solves arithmetic (AST eval, always on) and symbolic math (sympy) and gives the result to the model as verified context.",
        "fires": "MATH route", "flags": ["MATH_SOLVER_ENABLED"],
    },
    "TracebackEnricherStage": {
        "title": "Traceback enricher", "module": "pipeline/stages.py", "kind": "conditional",
        "what": "Adds runtime context to CODING requests that contain a traceback.",
        "fires": "CODING route", "flags": [],
    },
    "ContextTrimStage": {
        "title": "Context trim", "module": "pipeline/stages.py", "kind": "always",
        "what": "Trims the message history according to the route's memory mode (standard / extended / off).",
        "fires": "every request", "flags": [],
    },
    "PromptBuilderStage": {
        "title": "Prompt builder", "module": "pipeline/stages.py", "kind": "always",
        "what": "Injects the route's system prompt, temperature and think setting.",
        "fires": "every request", "flags": [],
    },
    "InferenceStage": {
        "title": "Inference", "module": "pipeline/stages.py · pipeline/tool_loop.py · pipeline/transport.py · check/", "kind": "always",
        "what": "Sends the request to Ollama and streams it back. Runs the tool loop (tools v2), mode A pre-resolved tools, the hallucination guard, per-model circuit breakers and fallback models. Finished answers go through the answer check (check/): arithmetic steps, and Python run in the sandbox.",
        "fires": "every request", "flags": ["TOOLS_V2_ENABLED", "CODE_SOLVE_ENABLED", "CHECK_ENABLED", "HALLUCINATION_GUARD_ENABLED", "INTERSTITIAL_ENABLED"],
        "always_on": True,    # its flags switch optional features, not the stage
    },
}

# ── router stages, in order (trace = RouteTrace field; method = plan.method when it decides) ──
ROUTER: list[dict] = [
    {"key": "preprocess", "num": "0", "title": "Preprocess", "module": "router/preprocess.py",
     "what": "Builds QueryContext: cleaned text, tokens and structural flags (code block, URL, numbers, traceback, math, SQL).", "flags": []},
    {"key": "lock", "num": "1", "title": "Locks", "module": "router/locks.py",
     "what": "Structural bypass: a traceback, code, SQL or arithmetic gives a hard LOCK band.", "flags": []},
    {"key": "structure", "num": "1.5", "title": "Structure", "module": "router/structure.py",
     "what": "Soft structural evidence scores per route.", "flags": []},
    {"key": "semantic_v2", "num": "2", "title": "Semantic v2", "module": "router/semantic_v2.py",
     "what": "Embedding similarity to route prototypes (bge-small via fastembed). The primary signal when on.", "flags": ["SEMANTIC_V2_ENABLED"]},
    {"key": "intent", "num": "3", "title": "Intents", "module": "router/intents.py",
     "what": "Regex intent patterns per route, from routes/definitions.", "flags": []},
    {"key": "domain", "num": "4", "title": "Domains", "module": "router/domains.py",
     "what": "Subject-area term scores.", "flags": []},
    {"key": "context_bias", "num": "5", "title": "Context", "module": "router/context.py",
     "what": "Conversational momentum: bias toward the routes of the last few turns.", "flags": []},
    {"key": "conflict", "num": "6", "title": "Conflicts", "module": "router/conflicts.py",
     "what": "A dominant intent suppresses weaker ones.", "flags": []},
    {"key": "confidence", "num": "7", "title": "Confidence", "module": "router/confidence.py",
     "what": "Weighted formula over all stage scores, giving the final route and band (LOCK, HIGH, MEDIUM, LOW).", "flags": [],
     "method": ["deterministic", "semantic"]},
    {"key": "learned", "num": "7b", "title": "Learned router", "module": "router/learned.py · config/router_model.npz",
     "what": "Calibrated classifier over the embedding plus all stage scores. Replaces 7 and 7.5 when it decides.",
     "flags": ["LEARNED_ROUTER_ENABLED", "SEMANTIC_V2_ENABLED"], "method": ["learned"]},
    {"key": "finetuned", "num": "7c", "title": "Fine-tuned router", "module": "router/finetuned.py · models/router-ft/",
     "what": "Fine-tuned two-head encoder (int8 ONNX): task and live-info need, and it reads the previous turn. Replaces the learned router when loaded.",
     "flags": ["FINETUNED_ROUTER_ENABLED"], "method": ["finetuned"]},
    {"key": "reranker", "num": "7.5", "title": "Reranker", "module": "router/reranker.py",
     "what": "Cross-encoder breaks close calls between the top 2 candidates.", "flags": ["RERANKER_ENABLED"], "method": ["reranker"]},
    {"key": "llm_classifier", "num": "8", "title": "LLM classifier", "module": "router/llm_classifier.py",
     "what": "A small LLM rescues LOW/MEDIUM-band decisions.", "flags": ["LLM_CLASSIFIER_ENABLED"], "method": ["llm_classifier"]},
    {"key": "semantic", "num": "9", "title": "Semantic v1 (legacy)", "module": "router/semantic.py",
     "what": "Legacy fastembed check, MEDIUM band only.", "flags": ["SEMANTIC_ENABLED"]},
    {"key": "live", "num": "9b", "title": "Live-info need", "module": "router/live.py",
     "what": "Task routes: SEARCH/WEATHER become a live-info need (web/weather) on top of a task route; its tools are added from the live: section of the tool policy.",
     "flags": ["TASK_ROUTES_ENABLED"]},
    {"key": "plan", "num": "10", "title": "Planner", "module": "router/planner.py",
     "what": "Maps route + band to the ExecutionPlan via the RouteRegistry (model, temperature, system prompt, memory, think).", "flags": []},
]

# ── things outside the pipeline ───────────────────────────────────────────────
SERVICES: list[dict] = [
    {"key": "client", "title": "Open WebUI / clients", "what": "Chat UI and any Ollama-API client. Talks to Krishna on :11435 as if it were Ollama.",
     "setting": None, "flags": []},
    {"key": "ollama", "title": "Ollama", "what": "Runs the models. Every route ends here; a few other Ollama API paths are passed through (see Passthrough proxy).",
     "setting": "OLLAMA_BASE_URL", "flags": []},
    {"key": "tool_service", "title": "Tool service", "what": "Separate service (tool-service/): web search, weather, fetch_url, run_python sandbox; /resolve for mode A; also an MCP server at /mcp.",
     "setting": "TOOL_SERVICE_URL", "flags": ["TOOLS_V2_ENABLED"]},
    {"key": "searxng", "title": "SearXNG", "what": "Meta search engine used by the tool service, the legacy tools and the hallucination guard.",
     "setting": "SEARXNG_BASE_URL", "flags": []},
]

SIDE: list[dict] = [
    {"key": "middleware", "title": "Middleware", "module": "middleware/ · main.py",
     "what": "Outermost first: RequestId → ResponseMetadata → Auth (AUTH_ENABLED) → ErrorEnvelope.", "flags": ["AUTH_ENABLED"],
     "always_on": True},
    {"key": "passthrough", "title": "Passthrough proxy", "module": "main.py",
     "what": "A short allowlist of Ollama paths (tags, version, ps, show, embed, embeddings) goes straight to Ollama, with hop-by-hop headers stripped. Anything else gets a 403.", "flags": []},
    {"key": "observability", "title": "Traces & dashboard", "module": "router/trace.py · dashboard/",
     "what": "Ring buffer of route traces (/api/krishna/debug), NDJSON trace log (TRACE_LOG_PATH), this dashboard.", "flags": ["DASHBOARD_ENABLED"]},
    {"key": "shadow", "title": "Shadow router", "module": "router/shadow.py",
     "what": "Runs classify() a second time in a thread pool and logs disagreements.", "flags": ["SHADOW_ROUTER_ENABLED"]},
]

FLAG_HELP: dict[str, str] = {
    "SAFETY_ENABLED": "safety heuristics (logs; 429 on repeated detections)",
    "SEMANTIC_V2_ENABLED": "embedding-first routing",
    "LEARNED_ROUTER_ENABLED": "learned router (config/router_model.npz)",
    "FINETUNED_ROUTER_ENABLED": "fine-tuned two-head router (models/router-ft)",
    "RERANKER_ENABLED": "cross-encoder tie-breaker",
    "LLM_CLASSIFIER_ENABLED": "LLM rescue for LOW/MEDIUM band",
    "SEMANTIC_ENABLED": "legacy semantic v1",
    "MATH_SOLVER_ENABLED": "sympy symbolic math",
    "TOOLS_ENABLED": "legacy tool loop",
    "TOOLS_V2_ENABLED": "tools via the tool service",
    "HALLUCINATION_GUARD_ENABLED": "uncertainty → SearXNG RAG retry",
    "CODE_SOLVE_ENABLED": "hard maths solved by a program run in the sandbox",
    "CHECK_ENABLED": "answer checks (arithmetic, code) with a footer",
    "TASK_ROUTES_ENABLED": "task routes + live-info need",
    "DASHBOARD_ENABLED": "this dashboard; full query text in traces",
    "SHADOW_ROUTER_ENABLED": "second classify() for disagreement logging",
    "AUTH_ENABLED": "Bearer auth",
    "INTERSTITIAL_ENABLED": "'Searching the web…' notices",
    "DEBUG_ROUTING": "full router trace at DEBUG level",
}


def _flag_value(name: str):
    return getattr(settings, name, None)


def _flag_on(name: str) -> bool:
    v = _flag_value(name)
    if name == "MODEL_SELECTION":
        return v == "registry"
    if name == "TOOL_MODE":
        return True
    return bool(v)


def _flags(names: list[str]) -> list[dict]:
    return [{"name": n, "value": _flag_value(n), "on": _flag_on(n)} for n in names]


def _state(names: list[str], any_on: bool = False) -> str:
    """on | off | partial. No boolean flags → on. Otherwise all on → on, some → partial (on if the
    flags are alternatives, any_on), none → off."""
    bools = [n for n in names if isinstance(_flag_value(n), bool)]
    if not bools:
        return "on"
    on = [_flag_on(n) for n in bools]
    return "on" if all(on) or (any_on and any(on)) else "partial" if any(on) else "off"


def _routes() -> list[dict]:
    import routes  # noqa: F401  (registers the definitions)
    from routes.registry import RouteRegistry

    def model(m):
        return getattr(settings, m, m) if m else None
    out = []
    for name, d in RouteRegistry.all().items():
        if settings.TASK_ROUTES_ENABLED and name in ("SEARCH", "WEATHER"):
            role = "live"        # task routes: not a route any more, a live-info need on top of a task
        elif name == "TITLE":
            role = "special"     # reached only via the title sentinel
        else:
            role = "task"
        out.append({
            "name": name, "role": role, "model": model(d.model), "model_high": model(d.model_high),
            "temperature": d.temperature, "memory_mode": d.memory_mode, "think": d.think,
            "timeout_s": d.timeout_seconds, "fallback": model(d.fallback_model),
            "tools": [t.name for t in d.tools], "hallucination_guard": d.hallucination_guard,
            "intent_patterns": len(d.intent_patterns), "prototypes": len(d.prototype_phrases),
        })
    return out


def all_flag_names() -> list[str]:
    fields = type(settings).model_fields
    return sorted(n for n, f in fields.items() if f.annotation is bool) + ["MODEL_SELECTION", "TOOL_MODE"]


def build() -> dict:
    from pipeline.stages import STAGES

    pipeline, undocumented = [], []
    for st in STAGES:
        name = type(st).__name__
        info = PIPELINE.get(name)
        if info is None:
            undocumented.append(name)
            doc = (type(st).__doc__ or "").strip().splitlines()
            info = {"title": name, "module": type(st).__module__, "kind": "always",
                    "what": doc[0] if doc else "(no description yet)", "fires": "?", "flags": []}
        pipeline.append({"key": name, **info, "flags": _flags(info["flags"]),
                         "state": "on" if info.get("always_on") else _state(info["flags"], info.get("any", False))})

    router = [{**r, "flags": _flags(r["flags"]), "state": _state(r["flags"])} for r in ROUTER]
    services = [{**s, "url": getattr(settings, s["setting"], None) if s["setting"] else None,
                 "flags": _flags(s["flags"]), "state": _state(s["flags"])} for s in SERVICES]
    side = [{**s, "flags": _flags(s["flags"]), "state": "on" if s.get("always_on") else _state(s["flags"])} for s in SIDE]
    flags = [{"name": n, "value": _flag_value(n), "on": _flag_on(n), "help": FLAG_HELP.get(n, "")}
             for n in all_flag_names()]
    return {
        "profile": os.environ.get("KRISHNA_PROFILE") or "(none)",
        "mode": {"model_selection": settings.MODEL_SELECTION, "task_routes": settings.TASK_ROUTES_ENABLED,
                 "tool_mode": settings.TOOL_MODE},
        "pipeline": pipeline, "router": router, "services": services, "side": side,
        "routes": _routes(), "flags": flags, "undocumented": undocumented,
    }
