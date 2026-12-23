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
            elapsed = time.monotonic() - state.opened_at
            if elapsed >= self._reset_seconds:
                state.is_open = False
                state.failures = 0
                log.warning(
                    "circuit_breaker: %s — OPEN → HALF-OPEN (was open %.1fs), allowing probe",
                    model, elapsed,
                )
                return True
            return False

    def record_success(self, model: str) -> None:
        with self._lock:
            state = self._states.get(model)
            if state is None:
                return
            was_open = state.is_open
            state.failures = 0
            state.is_open = False
            if was_open:
                elapsed = time.monotonic() - state.opened_at
                log.warning(
                    "circuit_breaker: %s — HALF-OPEN → CLOSED (probe succeeded after %.1fs)",
                    model, elapsed,
                )

    def record_failure(self, model: str) -> None:
        with self._lock:
            state = self._states.setdefault(model, CircuitState())
            was_open = state.is_open
            state.failures += 1
            state.last_failure = time.monotonic()
            if state.failures >= self._threshold and not was_open:
                state.is_open = True
                state.opened_at = time.monotonic()
                log.warning(
                    "circuit_breaker: %s — CLOSED → OPEN after %d consecutive failures (reset in %.0fs)",
                    model, state.failures, self._reset_seconds,
                )
            elif was_open:
                state.opened_at = time.monotonic()
                log.warning(
                    "circuit_breaker: %s — HALF-OPEN → OPEN (probe failed, failures=%d)",
                    model, state.failures,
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
