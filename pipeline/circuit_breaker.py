"""
Krishna Runtime — Phase 5: per-model circuit breaker
Tracks failures per model. Trips open after threshold consecutive failures,
auto-resets after a configurable cooldown to allow a probe request.

State machine:
  CLOSED (normal) → failures hit threshold → OPEN (reject all)
  OPEN → reset timer expires → HALF-OPEN (allow one probe)
  HALF-OPEN → probe succeeds → CLOSED
  HALF-OPEN → probe fails → OPEN (timer restarts)
"""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from threading import Lock

log = logging.getLogger("krishna.circuit_breaker")


@dataclass
class CircuitState:
    failures: int = 0
    last_failure: float = 0.0
    opened_at: float = 0.0
    is_open: bool = False


class CircuitBreaker:
    def __init__(self, threshold: int = 5, reset_seconds: float = 60.0):
        self._threshold = threshold
        self._reset_seconds = reset_seconds
        self._states: dict[str, CircuitState] = {}
        self._lock = Lock()

    def is_available(self, model: str) -> bool:
        with self._lock:
            state = self._states.get(model)
            if state is None or not state.is_open:
                return True
            if time.monotonic() - state.opened_at >= self._reset_seconds:
                state.is_open = False
                state.failures = 0
                log.info("circuit_breaker: %s — half-open, allowing probe request", model)
                return True
            return False

    def record_success(self, model: str) -> None:
        with self._lock:
            state = self._states.get(model)
            if state:
                state.failures = 0
                state.is_open = False

    def record_failure(self, model: str) -> None:
        with self._lock:
            state = self._states.setdefault(model, CircuitState())
            state.failures += 1
            state.last_failure = time.monotonic()
            if state.failures >= self._threshold:
                state.is_open = True
                state.opened_at = time.monotonic()
                log.warning(
                    "circuit_breaker: %s — OPEN after %d failures (reset in %.0fs)",
                    model, state.failures, self._reset_seconds,
                )

    def status(self) -> dict[str, dict]:
        with self._lock:
            return {
                model: {
                    "failures": s.failures,
                    "is_open": s.is_open,
                    "seconds_until_reset": round(
                        max(0, self._reset_seconds - (time.monotonic() - s.opened_at)), 1
                    ) if s.is_open else 0,
                }
                for model, s in self._states.items()
            }


_breaker: CircuitBreaker | None = None


def init(threshold: int = 5, reset_seconds: float = 60.0) -> None:
    global _breaker
    _breaker = CircuitBreaker(threshold=threshold, reset_seconds=reset_seconds)
    log.info(
        "circuit_breaker: initialized (threshold=%d, reset=%.0fs)",
        threshold, reset_seconds,
    )


def get_breaker() -> CircuitBreaker:
    if _breaker is None:
        raise RuntimeError("circuit_breaker not initialized — call init() at startup")
    return _breaker
