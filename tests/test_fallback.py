"""Tests for pipeline/fallback.py — fallback model chains."""
from __future__ import annotations

from pipeline.circuit_breaker import get_breaker
from pipeline.fallback import get_available_model, get_next_fallback, _build_chain


class TestGetAvailableModel:
    def test_returns_preferred_when_circuit_closed(self):
        assert get_available_model("GENERAL", "llama3.2:3b") == "llama3.2:3b"

    def test_returns_fallback_when_preferred_circuit_open(self):
        breaker = get_breaker()
        for _ in range(5):
            breaker.record_failure("llama3.2:3b")
        result = get_available_model("GENERAL", "llama3.2:3b")
        assert result == "llama3.2:1b"
        breaker.record_success("llama3.2:3b")

    def test_returns_none_when_all_circuits_open(self):
        breaker = get_breaker()
        chain = _build_chain("GENERAL", "llama3.2:3b")
        for model in chain:
            for _ in range(5):
                breaker.record_failure(model)
        result = get_available_model("GENERAL", "llama3.2:3b")
        assert result is None
        for model in chain:
            breaker.record_success(model)

    def test_preferred_not_in_chain_gets_prepended(self):
        result = get_available_model("GENERAL", "custom-model")
        assert result == "custom-model"

    def test_preferred_not_in_chain_falls_back_when_tripped(self):
        breaker = get_breaker()
        for _ in range(5):
            breaker.record_failure("custom-model")
        result = get_available_model("GENERAL", "custom-model")
        assert result == "llama3.2:1b"
        breaker.record_success("custom-model")

    def test_reasoning_fallback_chain(self):
        breaker = get_breaker()
        for _ in range(5):
            breaker.record_failure("qwen3:8b")
        result = get_available_model("REASONING", "qwen3:8b")
        assert result is not None
        assert result != "qwen3:8b"
        breaker.record_success("qwen3:8b")

    def test_coding_fallback_chain(self):
        breaker = get_breaker()
        for _ in range(5):
            breaker.record_failure("qwen2.5-coder:3b")
        result = get_available_model("CODING", "qwen2.5-coder:3b")
        assert result == "llama3.2:3b"
        breaker.record_success("qwen2.5-coder:3b")


class TestGetNextFallback:
    def test_returns_next_in_chain_after_failed(self):
        chain = _build_chain("REASONING", "qwen3:8b")
        assert len(chain) >= 2
        result = get_next_fallback("REASONING", "qwen3:8b")
        assert result == chain[1]

    def test_returns_none_for_unknown_route(self):
        result = get_next_fallback("NONEXISTENT", "some-model")
        assert result is None

    def test_returns_first_in_chain_when_failed_not_in_chain(self):
        result = get_next_fallback("GENERAL", "unknown-model")
        assert result == "llama3.2:1b"

    def test_skips_tripped_models(self):
        chain = _build_chain("REASONING", "qwen3:8b")
        breaker = get_breaker()
        for model in chain[1:]:
            for _ in range(5):
                breaker.record_failure(model)
        result = get_next_fallback("REASONING", "qwen3:8b")
        assert result is None
        for model in chain[1:]:
            breaker.record_success(model)

    def test_all_routes_have_fallback_models(self):
        from routes.registry import RouteRegistry
        for name, defn in RouteRegistry.all().items():
            if name == "TITLE":
                continue
            chain = _build_chain(name, "primary-model")
            assert len(chain) >= 2, f"{name} has no fallback_model"
