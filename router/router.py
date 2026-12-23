"""
Krishna Runtime — router orchestrator
Wires all pipeline stages in order and returns an ExecutionPlan.

Phase 4 pipeline (when SEMANTIC_V2_ENABLED=true):
  0. preprocess
  1. structural locks (early exit)
  1.5. structural evidence (soft scores)
  2. semantic_v2 scoring (primary signal)
  3. intent regex (fallback — weight 0 when semantic active)
  4. domain engine
  5. conversational context
  6. conflict resolution
  7. confidence aggregation (v2 weights when semantic active)
  8. LLM classifier rescue (LOW band only, optional)
  9. old semantic layer (v1, MEDIUM band only, when SEMANTIC_ENABLED)
  10. execution planning
"""
from __future__ import annotations

import logging
import time
from pathlib import Path

import yaml

from config.settings import settings
from .preprocess import preprocess
from . import finetuned
from .live import LIVE_ROUTES, fold_probs, fold_route
from .locks import check_locks
from .structure import score_structure
from .intents import score_intents
from .domains import score_domains
from .context import compute_context_bias
from .conflicts import compute_conflicts
from .confidence import compute_confidence
from .planner import build_plan, ExecutionPlan
from .semantic import score_semantic, apply_semantic_adjustment
from .semantic_v2 import score_semantic_v2
from . import llm_classifier
from . import reranker
from . import learned
from .features import build_vector
from .trace import RouteTrace, StageResult, emit
from . import shadow
from routes import RouteRegistry

log = logging.getLogger("krishna.router")

_PROTOTYPES: dict[str, list[str]] = {}


def _load_prototypes() -> dict[str, list[str]]:
    proto_path = Path(__file__).resolve().parent.parent / "config" / "prototypes.yaml"
    if proto_path.exists():
        with proto_path.open() as f:
            data = yaml.safe_load(f) or {}
        log.info("router: loaded %d prototype routes from %s", len(data), proto_path.name)
        return data
    log.warning("router: prototypes.yaml not found at %s — using route definitions", proto_path)
    return {
        defn.name: list(defn.prototype_phrases)
        for defn in RouteRegistry.all().values()
        if defn.prototype_phrases
    }


def _ensure_prototypes() -> dict[str, list[str]]:
    global _PROTOTYPES
    if not _PROTOTYPES:
        _PROTOTYPES = _load_prototypes()
    return _PROTOTYPES


def _resolve_model(route: str, band: str) -> str:
    defn = RouteRegistry.get(route)
    if band in ("HIGH", "LOCK") and defn.model_high:
        return getattr(settings, defn.model_high, defn.model_high)
    model_key = defn.model
    return getattr(settings, model_key, model_key)


def _previous_turns(body: dict, n: int = 2) -> list[dict]:
    """The n messages before the latest user turn, as {role, content} — the same shape
    and cut (last 2, 500 chars) as devtools.label import, so dashboard labels and chat
    export labels produce identical corpus entries."""
    msgs = []
    for m in body.get("messages") or []:
        if m.get("role") not in ("user", "assistant"):
            continue
        c = m.get("content", "")
        if isinstance(c, list):
            c = " ".join(p.get("text", "") for p in c if isinstance(p, dict))
        c = str(c).strip()
        if c:
            msgs.append({"role": m["role"], "content": c[:500]})
    if msgs and msgs[-1]["role"] == "user":
        msgs = msgs[:-1]
    return msgs[-n:]


_finetuned_tried = False


def _finetuned_ready() -> bool:
    """Lazy load on first use (main.py's startup is left alone); a failed load isn't retried."""
    global _finetuned_tried
    if not settings.FINETUNED_ROUTER_ENABLED:
        return False
    if not finetuned.is_available() and not _finetuned_tried:
        _finetuned_tried = True
        finetuned.load(settings.FINETUNED_ROUTER_PATH)
    return finetuned.is_available()


async def classify(body: dict) -> ExecutionPlan:
    """Full routing pipeline. Returns an ExecutionPlan."""
    start = time.perf_counter()
    trace = RouteTrace()

    # ── Stage 0: Preprocess ───────────────────────────────────────────────────
    ctx = preprocess(body, trace)
    if settings.DASHBOARD_ENABLED:          # dev only: full text so the dashboard can label it
        trace.query = ctx.raw_text[:4000]
        trace.history = _previous_turns(body)

    if not ctx.cleaned_text:
        plan, trace_dict = _make_plan("GENERAL", 1.0, "HIGH", "deterministic", trace, start, scores={})
        if isinstance(plan, ExecutionPlan):
            plan._trace_dict = trace_dict
        return plan

    # ── Stage 1: Structural locks ─────────────────────────────────────────────
    lock_result = check_locks(ctx, trace)
    if lock_result:
        lock_route, _ = lock_result
        if settings.TASK_ROUTES_ENABLED:
            lock_route, trace.live = fold_route(lock_route)
        plan, trace_dict = _make_plan(lock_route, 1.0, "LOCK", "lock", trace, start, scores={})
        if isinstance(plan, ExecutionPlan):
            plan._trace_dict = trace_dict
            plan.live = trace.live
        return plan

    # ── Stage 1.5: Structural evidence (soft scores) ─────────────────────────
    structure_scores = score_structure(ctx, trace)

    # ── Stage 2: Semantic v2 (primary signal when enabled) ───────────────────
    semantic_scores: dict[str, float] = {}
    use_learned = settings.LEARNED_ROUTER_ENABLED and learned.is_available()
    if settings.SEMANTIC_V2_ENABLED or use_learned:
        prototypes = _ensure_prototypes()
        semantic_scores = score_semantic_v2(ctx.cleaned_text, prototypes, trace)
        if settings.RERANKER_ENABLED:
            reranker.set_prototypes(prototypes)

    # ── Stage 3: Intent engine (fallback when semantic unavailable) ──────────
    intent_scores, raw_intent_scores = score_intents(ctx, trace)

    # ── Stage 4: Domain engine ────────────────────────────────────────────────
    domain_scores = score_domains(ctx, trace)

    # ── Stage 5: Conversational context bias ──────────────────────────────────
    context_scores = compute_context_bias(body, trace, window_size=settings.CONTEXT_WINDOW_SIZE)

    # ── Stage 6: Conflict resolution ──────────────────────────────────────────
    conflict_penalties = compute_conflicts(intent_scores, trace, raw_intent_scores)

    # ── Stage 7: Confidence aggregation ───────────────────────────────────────
    route, confidence, band = compute_confidence(
        intent_scores      = intent_scores,
        structure_scores   = structure_scores,
        domain_scores      = domain_scores,
        context_scores     = context_scores,
        conflict_penalties = conflict_penalties,
        lock_route         = None,
        confidence_high    = settings.CONFIDENCE_HIGH,
        confidence_medium  = settings.CONFIDENCE_MEDIUM,
        trace              = trace,
        semantic_scores    = semantic_scores if semantic_scores else None,
    )

    # ── Stage 7b: Learned router (replaces 7 + 7.5 when enabled) ─────────────
    method = "semantic" if semantic_scores else "deterministic"
    learned_used = False
    if use_learned:
        t0 = time.perf_counter()
        vec = build_vector(ctx, {
            "semantic_v2": semantic_scores, "intent": intent_scores, "domain": domain_scores,
            "structure": structure_scores, "context": context_scores, "conflict": conflict_penalties,
        })
        if vec is not None:
            probs = learned.predict(vec)
            if settings.TASK_ROUTES_ENABLED:
                task_probs, trace.live, trace.live_score = fold_probs(probs, settings.LIVE_THRESHOLD)
                route, confidence, band = learned.decide(task_probs)
            else:
                route, confidence, band = learned.decide(probs)
            method, learned_used = "learned", True
            trace.learned = StageResult(
                scores=probs, fired=f"winner={route} p={confidence:.3f} band={band}",
                latency_ms=round((time.perf_counter() - t0) * 1000, 3),
            )

    # ── Stage 7c: Fine-tuned two-head router (replaces 7b when its model loaded) ──
    if _finetuned_ready():
        t0 = time.perf_counter()
        pred = finetuned.predict_body(body)
        route, confidence, band, live, live_p = finetuned.decide(pred)
        if settings.TASK_ROUTES_ENABLED:
            trace.live, trace.live_score = live, live_p
        elif route == "GENERAL" and live:              # 7-route mode: GENERAL + live = SEARCH / WEATHER
            route = next(r for r, k in LIVE_ROUTES.items() if k == live)
        method, learned_used = "finetuned", True
        trace.finetuned = StageResult(
            scores={k: round(v, 4) for k, v in pred["task_probs"].items()},
            fired=f"task={route} p={confidence:.3f} band={band} live={live} p_live={live_p:.3f}",
            latency_ms=round((time.perf_counter() - t0) * 1000, 3),
        )

    # ── Stage 7.5: Cross-encoder reranker (close calls only) ────────────────
    if not learned_used and settings.RERANKER_ENABLED and reranker.is_available() and band in ("HIGH", "MEDIUM"):
        rerank_result = reranker.rerank_top_candidates(
            ctx.cleaned_text, trace.confidence.scores, trace,
            margin_threshold=settings.RERANKER_MARGIN_THRESHOLD,
        )
        if rerank_result:
            route, confidence = rerank_result
            method = "reranker"

    # ── Stage 8: LLM classifier rescue (LOW + MEDIUM band) ──────────────────
    # Skipped when the learned router decided: on the laptop eval (2026-12-22) small LLMs
    # (llama3.2:3b, qwen3:1.7b) were *less* accurate than the learned router on its own
    # MEDIUM cases. Re-measure with devtools.eval_escalation before re-enabling.
    if band in ("LOW", "MEDIUM") and settings.LLM_CLASSIFIER_ENABLED and not learned_used:
        llm_result = await llm_classifier.classify_low(
            ctx.cleaned_text, settings.LLM_CLASSIFIER_MODEL, trace,
            current_route=route, current_band=band,
        )
        if llm_result:
            route, confidence = llm_result
            if band == "LOW":
                band = "MEDIUM"
            method = "llm_classifier"

    # ── Stage 9: Semantic layer v1 (MEDIUM band, legacy) ─────────────────────
    if settings.SEMANTIC_ENABLED and not settings.SEMANTIC_V2_ENABLED and band == "MEDIUM":
        sem_scores = score_semantic(ctx.cleaned_text, trace)
        route, confidence, band = apply_semantic_adjustment(
            route, confidence, band, sem_scores, trace
        )

    # ── Stage 10: Execution planning ──────────────────────────────────────────
    scores = {
        "intent":    intent_scores,
        "structure": structure_scores,
        "domain":    domain_scores,
        "context":   context_scores,
        "conflict":  conflict_penalties,
    }
    if semantic_scores:
        scores["semantic_v2"] = semantic_scores

    if settings.TASK_ROUTES_ENABLED and not learned_used:
        route, trace.live = fold_route(route)

    plan, trace_dict = _make_plan(route, confidence, band, method, trace, start, scores)
    if isinstance(plan, ExecutionPlan):
        plan._trace_dict = trace_dict
        plan.live = trace.live

    if settings.SHADOW_ROUTER_ENABLED:
        shadow.submit(body, plan.route, plan.confidence_band, plan.confidence)

    return plan


def _make_plan(
    route:    str,
    conf:     float,
    band:     str,
    method:   str,
    trace:    RouteTrace,
    start:    float,
    scores:   dict,
) -> tuple[ExecutionPlan, dict | None]:
    model = _resolve_model(route, band)
    plan  = build_plan(
        route      = route,
        confidence = conf,
        band       = band,
        method     = method,
        model      = model,
        scores     = scores,
    )
    trace.final_route      = route
    trace.confidence_band  = band
    trace.confidence_score = conf
    trace.model            = model
    trace.method           = method
    trace_dict = emit(trace, start)
    return plan, trace_dict
