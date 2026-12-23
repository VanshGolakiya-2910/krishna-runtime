"""
Krishna Runtime — route trace
Built first so every subsequent stage has somewhere to write output.
Emits a one-line INFO log every request; full JSON trace at DEBUG level.
"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
from collections import deque
import json
import logging
import threading
import time
import uuid
from pathlib import Path

log = logging.getLogger("krishna.router.trace")


@dataclass
class StageResult:
    scores:     dict[str, float] = field(default_factory=dict)
    fired:      str | None = None   # which pattern/keyword triggered (for debug)
    latency_ms: float = 0.0


@dataclass
class RouteTrace:
    query_preview:    str = ""          # first 80 chars — never log the full query
    preprocess:       StageResult = field(default_factory=StageResult)
    lock:             StageResult = field(default_factory=StageResult)
    structure:        StageResult = field(default_factory=StageResult)
    intent:           StageResult = field(default_factory=StageResult)
    domain:           StageResult = field(default_factory=StageResult)
    context_bias:     StageResult = field(default_factory=StageResult)
    conflict:         StageResult = field(default_factory=StageResult)
    confidence:       StageResult = field(default_factory=StageResult)
    semantic:         StageResult | None = None     # Phase 3 (v1)
    semantic_v2:      StageResult | None = None     # Phase 4
    reranker:         StageResult | None = None     # Phase 8
    llm_classifier:   StageResult | None = None     # Phase 4
    learned:          StageResult | None = None     # learned router (probabilities)
    finetuned:        StageResult | None = None     # fine-tuned router (task probabilities)
    live:             str | None = None             # TASK_ROUTES_ENABLED: "web" | "weather" | None
    live_score:       float | None = None           # folded P(SEARCH)+P(WEATHER), learned router only
    final_route:      str = ""
    confidence_band:  str = ""
    confidence_score: float = 0.0
    model:            str = ""
    method:           str = ""          # "lock" | "deterministic" | "semantic"
    total_latency_ms: float = 0.0
    execution:        dict | None = None
    query:            str | None = None     # full text — only when DASHBOARD_ENABLED (dev)
    history:          list | None = None    # previous 2 messages {role, content} — only when DASHBOARD_ENABLED


class TraceBuffer:
    """Fixed-size ring buffer of recent RouteTrace dicts for /api/krishna/debug."""

    def __init__(self, maxsize: int = 100) -> None:
        self._buf: deque[dict] = deque(maxlen=maxsize)

    def add(self, trace: RouteTrace) -> dict:
        d = asdict(trace)
        d["id"] = uuid.uuid4().hex[:12]
        d["ts"] = round(time.time(), 3)
        self._buf.appendleft(d)
        write_trace_log(d)
        return d

    def get(self, trace_id: str) -> dict | None:
        return next((d for d in self._buf if d.get("id") == trace_id), None)

    def recent(self, n: int = 20) -> list[dict]:
        return list(self._buf)[:n]

    def stats(self) -> dict:
        items = list(self._buf)
        if not items:
            return {"total": 0}
        total = len(items)
        routes  = [t["final_route"]      for t in items]
        bands   = [t["confidence_band"]  for t in items]
        methods = [t["method"]           for t in items]

        # per-route average latency
        latency_by_route: dict[str, list[float]] = {}
        for t in items:
            latency_by_route.setdefault(t["final_route"], []).append(t["total_latency_ms"])
        avg_latency_by_route = {
            r: round(sum(lats) / len(lats), 2)
            for r, lats in latency_by_route.items()
        }

        # runner-up route on GENERAL fallbacks — reveals which patterns need work
        general_runner_ups: dict[str, int] = {}
        for t in items:
            if t["final_route"] == "GENERAL" and t["method"] != "lock":
                intent_scores = t.get("intent", {}).get("scores", {})
                others = {r: s for r, s in intent_scores.items() if r != "GENERAL"}
                if others:
                    runner_up = max(others, key=others.get)
                    if others[runner_up] > 0:
                        general_runner_ups[runner_up] = general_runner_ups.get(runner_up, 0) + 1

        return {
            "total":                  total,
            "route_counts":           {r: routes.count(r)  for r in set(routes)},
            "confidence_band_counts": {b: bands.count(b)   for b in set(bands)},
            "method_counts":          {m: methods.count(m) for m in set(methods)},
            "lock_rate":              round(methods.count("lock") / total, 3),
            "general_rate":           round(routes.count("GENERAL") / total, 3),
            "avg_latency_ms":         round(sum(t["total_latency_ms"] for t in items) / total, 2),
            "avg_latency_by_route":   avg_latency_by_route,
            "general_runner_ups":     general_runner_ups,
        }


# ── Optional on-disk trace log (TRACE_LOG_PATH, dev) ────────────────────────
# Append-only NDJSON. A trace is written when routed and again when its response
# finishes (with `execution`); readers keep the last record per id.
_log_lock = threading.Lock()


def write_trace_log(d: dict) -> None:
    path = getattr(_settings(), "TRACE_LOG_PATH", "")
    if not path:
        return
    try:
        line = json.dumps(d, default=str, ensure_ascii=False)
        with _log_lock:
            Path(path).parent.mkdir(parents=True, exist_ok=True)
            with open(path, "a", encoding="utf-8") as fh:
                fh.write(line + "\n")
    except OSError as e:                      # never break a request over logging
        log.warning("trace log write failed: %s", e)


def trace_done(d: dict | None) -> None:
    """Called when the response has finished and `execution` is attached."""
    if d is not None:
        write_trace_log(d)


def _settings():
    from config.settings import settings
    return settings


# Module-level singleton — imported by main.py for the debug endpoint
_buffer: TraceBuffer | None = None


def get_buffer() -> TraceBuffer:
    return _buffer  # type: ignore[return-value]


def init_buffer(maxsize: int) -> None:
    """Called once at startup with the configured size."""
    global _buffer
    _buffer = TraceBuffer(maxsize=maxsize)


def emit(trace: RouteTrace, start: float) -> dict | None:
    """Finalize timing, write to log, push to ring buffer. Returns the stored dict."""
    trace.total_latency_ms = round((time.perf_counter() - start) * 1000, 2)

    if trace.final_route == "GENERAL" and trace.method != "lock":
        intent_scores = trace.intent.scores
        others = {r: s for r, s in intent_scores.items() if r != "GENERAL"}
        runner_up = max(others, key=others.get, default="none") if others else "none"
        log.info(
            "route=GENERAL band=%s confidence=%.2f model=%s method=%s "
            "latency=%.1fms fallback reason=low_confidence runner_up=%s(%.2f)",
            trace.confidence_band,
            trace.confidence_score,
            trace.model,
            trace.method,
            trace.total_latency_ms,
            runner_up,
            intent_scores.get(runner_up, 0.0),
        )
    else:
        log.info(
            "route=%s band=%s confidence=%.2f model=%s method=%s latency=%.1fms",
            trace.final_route,
            trace.confidence_band,
            trace.confidence_score,
            trace.model,
            trace.method,
            trace.total_latency_ms,
        )

    if log.isEnabledFor(logging.DEBUG):
        log.debug("trace %s", json.dumps(asdict(trace), default=str))

    if _buffer is not None:
        return _buffer.add(trace)
    return None
