"""Tests for pipeline/timeout.py — per-route timeout configuration."""
from __future__ import annotations

import httpx

from pipeline.timeout import get_timeout, TimeoutConfig


def test_known_routes_return_correct_defaults():
    assert get_timeout("WEATHER").inference == 60.0
    assert get_timeout("REASONING").inference == 180.0
    assert get_timeout("CODING").inference == 90.0
    assert get_timeout("CREATIVE").inference == 120.0
    assert get_timeout("GENERAL").inference == 60.0
    assert get_timeout("SEARCH").inference == 60.0
    assert get_timeout("MATH").inference == 60.0


def test_unknown_route_returns_fallback():
    cfg = get_timeout("NONEXISTENT")
    assert cfg.inference == 30.0
    assert cfg.connect == 3.0


def test_all_routes_have_connect_timeout():
    for route in ("GENERAL", "CODING", "MATH", "CREATIVE", "REASONING", "SEARCH", "WEATHER"):
        assert get_timeout(route).connect == 3.0


def test_as_httpx_returns_httpx_timeout():
    cfg = get_timeout("WEATHER")
    timeout = cfg.as_httpx()
    assert isinstance(timeout, httpx.Timeout)
    assert timeout.connect == 3.0
    assert timeout.read == 60.0


def test_settings_override_changes_inference(monkeypatch):
    from config import settings as settings_mod
    monkeypatch.setattr(settings_mod.settings, "TIMEOUT_WEATHER", 99.0)
    cfg = get_timeout("WEATHER")
    assert cfg.inference == 99.0
    assert cfg.connect == 3.0


def test_timeout_config_is_frozen():
    cfg = TimeoutConfig(connect=1.0, inference=2.0, tool_call=3.0)
    try:
        cfg.connect = 99.0
        assert False, "should be frozen"
    except AttributeError:
        pass
