"""
Krishna Runtime — main entry point
Ollama-compatible API proxy on port 11435.
Intercepts /api/chat and /api/generate for pipeline processing.
Passes everything else straight through to real Ollama on 11434.
"""

import json
import httpx
import logging
from fastapi import FastAPI, Request, Response, Query
from fastapi.responses import StreamingResponse, JSONResponse
from contextlib import asynccontextmanager

from pipeline.orchestrator import run_pipeline
from config.settings import settings
from router.trace import init_buffer, get_buffer
from router import semantic, shadow, embeddings
from router import llm_classifier, reranker, learned
from pipeline import circuit_breaker
from middleware.auth import AuthMiddleware
from middleware.error_envelope import ErrorEnvelopeMiddleware
from middleware.response_metadata import ResponseMetadataMiddleware
from middleware.request_id import RequestIdMiddleware
import tools  # noqa: F401 — triggers builtin tool registration

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
)
log = logging.getLogger("krishna.main")

# When DEBUG_ROUTING=true, set krishna.router.* to DEBUG without making
# httpx/uvicorn/fastapi verbose — keeps output readable
if settings.DEBUG_ROUTING:
    for _name in ("krishna.router", "krishna.router.trace", "krishna.router.lock", "krishna.pipeline"):
        logging.getLogger(_name).setLevel(logging.DEBUG)


@asynccontextmanager
async def lifespan(app: FastAPI):
    from routes import ROUTES
    log.info("Registered routes: %s", ROUTES)
    assert len(ROUTES) >= 7, f"Expected at least 7 routes, got {len(ROUTES)}: {ROUTES}"

    init_buffer(settings.TRACE_BUFFER_SIZE)
    circuit_breaker.init(
        threshold=settings.CIRCUIT_BREAKER_THRESHOLD,
        reset_seconds=settings.CIRCUIT_BREAKER_RESET_SECONDS,
    )
    log.info("Krishna Runtime starting on port %s", settings.KRISHNA_PORT)
    log.info("Proxying to Ollama at %s", settings.OLLAMA_BASE_URL)
    log.info("Debug routing: %s", settings.DEBUG_ROUTING)
    if settings.SEMANTIC_ENABLED:
        ok = semantic.warmup(settings.SEMANTIC_MODEL)
        if not ok:
            log.warning("Semantic layer requested but fastembed unavailable — falling back to deterministic only")
    if settings.SEMANTIC_V2_ENABLED or settings.LEARNED_ROUTER_ENABLED:
        ok = embeddings.init(settings.EMBEDDING_MODEL)
        if not ok:
            log.warning("Semantic v2 requested but fastembed unavailable — falling back to regex")
        else:
            from router.router import _ensure_prototypes
            embeddings.build_prototype_centroids(_ensure_prototypes())
    if settings.LEARNED_ROUTER_ENABLED:
        if not (embeddings.is_available() and learned.load(settings.LEARNED_ROUTER_PATH)):
            log.warning("Learned router requested but unavailable — using the weighted formula")
    if settings.RERANKER_ENABLED:
        ok = reranker.init(settings.RERANKER_MODEL)
        if not ok:
            log.warning("Reranker requested but cross-encoder unavailable")
    if settings.LLM_CLASSIFIER_ENABLED:
        llm_classifier.init(settings.OLLAMA_BASE_URL)
    if settings.SHADOW_ROUTER_ENABLED:
        shadow.init()
    async with httpx.AsyncClient(
        base_url=settings.OLLAMA_BASE_URL,
        timeout=httpx.Timeout(300.0, connect=5.0),
    ) as client:
        app.state.ollama = client
        yield
    log.info("Krishna Runtime shutting down")


MAX_BODY_BYTES = 10 * 1024 * 1024  # 10 MB

app = FastAPI(title="Krishna Runtime", lifespan=lifespan)

# Middleware — last registered = outermost = runs first
app.add_middleware(ErrorEnvelopeMiddleware)
app.add_middleware(AuthMiddleware)
app.add_middleware(ResponseMetadataMiddleware)
app.add_middleware(RequestIdMiddleware)

# Dev dashboard (404 unless DASHBOARD_ENABLED) — registered before the passthrough catch-all
from dashboard import router as dashboard_router  # noqa: E402
app.include_router(dashboard_router)


# ── Pipeline endpoints ─────────────────────────────────────────────────────────

@app.post("/api/chat")
async def chat(request: Request):
    raw_body = await request.body()
    if len(raw_body) > MAX_BODY_BYTES:
        return JSONResponse(status_code=413, content={"error": "Request body too large"})
    try:
        body = json.loads(raw_body)
    except (json.JSONDecodeError, ValueError) as e:
        return JSONResponse(status_code=400, content={"error": f"Invalid JSON: {e}"})
    rid = getattr(request.state, "request_id", "?")
    log.info("→ /api/chat model=%s rid=%s", body.get("model", "?"), rid)
    return await run_pipeline(request, body, app.state.ollama, endpoint="/api/chat")


@app.post("/api/generate")
async def generate(request: Request):
    raw_body = await request.body()
    if len(raw_body) > MAX_BODY_BYTES:
        return JSONResponse(status_code=413, content={"error": "Request body too large"})
    try:
        body = json.loads(raw_body)
    except (json.JSONDecodeError, ValueError) as e:
        return JSONResponse(status_code=400, content={"error": f"Invalid JSON: {e}"})
    rid = getattr(request.state, "request_id", "?")
    log.info("→ /api/generate model=%s rid=%s", body.get("model", "?"), rid)
    return await run_pipeline(request, body, app.state.ollama, endpoint="/api/generate")


# ── Observability ─────────────────────────────────────────────────────────────

@app.get("/api/krishna/debug")
async def debug_traces(n: int = Query(default=20, ge=1, le=100)):
    """Return the last N route traces from the in-memory ring buffer."""
    traces = get_buffer().recent(n)
    return JSONResponse({"count": len(traces), "traces": traces})


@app.get("/api/krishna/stats")
async def routing_stats():
    """Aggregated routing statistics: route counts, confidence bands, latency, GENERAL runner-ups."""
    return JSONResponse(get_buffer().stats())


# ── Tool telemetry ───────────────────────────────────────────────────────────

@app.get("/api/krishna/models")
async def models_endpoint():
    """Model selection view: catalog + which model each route would get right now."""
    from pipeline.model_catalog import get_catalog
    from pipeline.stages import _registry, _selection_policy
    from pipeline.model_select import select
    from pipeline.circuit_breaker import get_breaker
    from routes.registry import RouteRegistry

    out: dict = {"mode": settings.MODEL_SELECTION}
    snap = await get_catalog().refresh(app.state.ollama)
    if snap is None:
        out["error"] = "Ollama catalog unavailable"
        return JSONResponse(out)
    out["installed"] = {
        n: {"size_gb": i.size_gb, "capabilities": sorted(i.capabilities), "context": i.context_length,
            "loaded": n in snap.loaded}
        for n, i in sorted(snap.installed.items())
    }
    routes = {}
    for name, defn in RouteRegistry.all().items():
        normal = select(name.lower(), snap, _registry(), _selection_policy(), is_available=get_breaker().is_available)
        entry = {"normal": normal.to_dict()}
        if defn.model_high is not None:
            entry["high_band"] = select(name.lower(), snap, _registry(), _selection_policy(), quality=True,
                                        is_available=get_breaker().is_available).to_dict()
        routes[name] = entry
    out["routes"] = routes
    return JSONResponse(out)


@app.get("/api/krishna/tools")
async def tool_telemetry():
    from tools.executor import get_metrics
    from tools.registry import ToolRegistry

    registered = {
        name: {
            "description": defn.description,
            "cacheable": defn.cacheable,
            "retryable": defn.retryable,
            "timeout": defn.timeout,
        }
        for name, defn in ToolRegistry.all().items()
    }
    return JSONResponse({"registered_tools": registered, "metrics": get_metrics()})


# ── Health endpoint ───────────────────────────────────────────────────────────

@app.get("/api/krishna/health")
async def health():
    checks: dict = {}

    checks["krishna"] = {"status": "ok", "version": "0.3.0"}

    try:
        rsp = await app.state.ollama.get("/api/tags", timeout=3.0)
        rsp.raise_for_status()
        models = [m["name"] for m in rsp.json().get("models", [])]
        checks["ollama"] = {"status": "ok", "models_loaded": len(models)}
    except Exception as e:
        checks["ollama"] = {"status": "error", "detail": str(e)}

    cb_status = circuit_breaker.get_breaker().status()
    open_circuits = [m for m, s in cb_status.items() if s["is_open"]]
    checks["circuit_breaker"] = {
        "status": "degraded" if open_circuits else "ok",
        "open_circuits": open_circuits,
    }

    overall = "ok"
    if checks["ollama"]["status"] != "ok":
        overall = "error"
    elif checks["circuit_breaker"]["status"] != "ok":
        overall = "degraded"

    return JSONResponse({"status": overall, "checks": checks})


# ── Admin config ─────────────────────────────────────────────────────────────

@app.get("/api/krishna/config")
async def config_endpoint():
    from routes.registry import RouteRegistry

    routes_summary = {}
    for name, defn in RouteRegistry.all().items():
        routes_summary[name] = {
            "model": defn.model,
            "model_high": defn.model_high,
            "temperature": defn.temperature,
            "memory_mode": defn.memory_mode,
            "think": defn.think,
            "tools": [t.name for t in defn.tools] if defn.tools else [],
        }

    return JSONResponse({
        "version": "0.3.0",
        "routes": routes_summary,
        "features": {
            "semantic_v2": settings.SEMANTIC_V2_ENABLED,
            "llm_classifier": settings.LLM_CLASSIFIER_ENABLED,
            "tools": settings.TOOLS_ENABLED,
            "hallucination_guard": settings.HALLUCINATION_GUARD_ENABLED,
            "safety": settings.SAFETY_ENABLED,
            "math_solver": settings.MATH_SOLVER_ENABLED,
            "interstitials": settings.INTERSTITIAL_ENABLED,
            "auth": settings.AUTH_ENABLED,
        },
        "thresholds": {
            "confidence_high": settings.CONFIDENCE_HIGH,
            "confidence_medium": settings.CONFIDENCE_MEDIUM,
        },
    })


# ── Passthrough — allowlisted Ollama endpoints only ──────────────────────────

_ALLOWED_PASSTHROUGH = {
    ("GET",  "/api/tags"),
    ("GET",  "/api/version"),
    ("GET",  "/api/ps"),
    ("POST", "/api/embed"),
    ("POST", "/api/embeddings"),
    ("POST", "/api/show"),
    ("HEAD", "/api/tags"),
    ("HEAD", "/api/version"),
}

_HOP_BY_HOP = frozenset({
    "transfer-encoding", "content-encoding", "content-length",
    "connection", "keep-alive", "te", "trailers", "upgrade",
})


@app.api_route(
    "/{path:path}",
    methods=["GET", "POST", "PUT", "DELETE", "HEAD", "OPTIONS", "PATCH"],
)
async def passthrough(path: str, request: Request):
    full_path = f"/{path}"
    if (request.method, full_path) not in _ALLOWED_PASSTHROUGH:
        log.warning("blocked non-allowlisted endpoint: %s %s", request.method, full_path)
        return JSONResponse(
            status_code=403,
            content={"error": f"Endpoint {request.method} {full_path} is not exposed through Krishna Runtime"},
        )

    client: httpx.AsyncClient = app.state.ollama
    url = full_path
    if request.url.query:
        url += f"?{request.url.query}"

    body = await request.body()
    headers = {
        k: v for k, v in request.headers.items()
        if k.lower() not in ("host", "content-length")
    }

    log.debug("↔ passthrough %s", full_path)

    rsp = await client.request(
        method=request.method,
        url=url,
        content=body,
        headers=headers,
    )

    safe_headers = {k: v for k, v in rsp.headers.items() if k.lower() not in _HOP_BY_HOP}

    return Response(
        content=rsp.content,
        status_code=rsp.status_code,
        headers=safe_headers,
    )
