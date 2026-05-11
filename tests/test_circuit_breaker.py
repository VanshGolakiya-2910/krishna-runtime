"""Tests for pipeline/circuit_breaker.py — per-model circuit breaker."""
from __future__ import annotations

import time
from unittest.mock import patch

from pipeline.circuit_breaker import CircuitBreaker, init, get_breaker


class TestCircuitBreaker:
    def _make(self, threshold: int = 3, reset_seconds: float = 1.0) -> CircuitBreaker:
        return CircuitBreaker(threshold=threshold, reset_seconds=reset_seconds)

    def test_new_model_is_available(self):
        cb = self._make()
        assert cb.is_available("llama3.2:3b") is True

    def test_failures_below_threshold_stay_closed(self):
        cb = self._make(threshold=3)
        cb.record_failure("llama3.2:3b")
        cb.record_failure("llama3.2:3b")
        assert cb.is_available("llama3.2:3b") is True

    def test_failures_at_threshold_trips_open(self):
        cb = self._make(threshold=3)
        for _ in range(3):
            cb.record_failure("llama3.2:3b")
        assert cb.is_available("llama3.2:3b") is False

    def test_open_circuit_rejects_requests(self):
        cb = self._make(threshold=2)
        cb.record_failure("model-a")
        cb.record_failure("model-a")
        assert cb.is_available("model-a") is False

    def test_success_resets_failure_count(self):
        cb = self._make(threshold=3)
        cb.record_failure("model-a")
        cb.record_failure("model-a")
        cb.record_success("model-a")
        cb.record_failure("model-a")
        cb.record_failure("model-a")
        assert cb.is_available("model-a") is True

    def test_success_closes_open_circuit(self):
        cb = self._make(threshold=2)
        cb.record_failure("model-a")
        cb.record_failure("model-a")
        assert cb.is_available("model-a") is False
        cb.record_success("model-a")
        assert cb.is_available("model-a") is True

    def test_half_open_after_reset_timeout(self):
        cb = self._make(threshold=2, reset_seconds=0.1)
        cb.record_failure("model-a")
        cb.record_failure("model-a")
        assert cb.is_available("model-a") is False
        time.sleep(0.15)
        assert cb.is_available("model-a") is True

    def test_half_open_probe_failure_reopens(self):
        cb = self._make(threshold=2, reset_seconds=0.1)
        cb.record_failure("model-a")
        cb.record_failure("model-a")
        time.sleep(0.15)
        assert cb.is_available("model-a") is True
        cb.record_failure("model-a")
        cb.record_failure("model-a")
        assert cb.is_available("model-a") is False

    def test_per_model_isolation(self):
        cb = self._make(threshold=2)
        cb.record_failure("model-a")
        cb.record_failure("model-a")
        assert cb.is_available("model-a") is False
        assert cb.is_available("model-b") is True

    def test_status_empty_when_no_activity(self):
        cb = self._make()
        assert cb.status() == {}

    def test_status_reports_failures_and_open_state(self):
        cb = self._make(threshold=2)
        cb.record_failure("model-a")
        status = cb.status()
        assert status["model-a"]["failures"] == 1
        assert status["model-a"]["is_open"] is False

        cb.record_failure("model-a")
        status = cb.status()
        assert status["model-a"]["is_open"] is True
        assert status["model-a"]["seconds_until_reset"] > 0

    def test_status_shows_zero_reset_for_closed(self):
        cb = self._make(threshold=5)
        cb.record_failure("model-a")
        status = cb.status()
        assert status["model-a"]["seconds_until_reset"] == 0

    def test_success_on_unknown_model_is_noop(self):
        cb = self._make()
        cb.record_success("never-seen")
        assert cb.status() == {}


class TestModuleLevelInit:
    def test_init_and_get_breaker(self):
        init(threshold=10, reset_seconds=30.0)
        breaker = get_breaker()
        assert breaker is not None
        assert breaker.is_available("any-model") is True

    def test_get_breaker_raises_before_init(self):
        import pipeline.circuit_breaker as mod
        old = mod._breaker
        try:
            mod._breaker = None
            try:
                get_breaker()
                assert False, "should have raised"
            except RuntimeError:
                pass
        finally:
            mod._breaker = old
