"""Tests for tools/cache.py — TTL cache."""
from __future__ import annotations

import time
from unittest.mock import patch

from tools.cache import ToolCache


class TestToolCache:
    def test_get_miss(self):
        cache = ToolCache()
        assert cache.get("tool", {"q": "hello"}) is None

    def test_set_and_get_hit(self):
        cache = ToolCache()
        cache.set("tool", {"q": "hello"}, "result", ttl=60)
        assert cache.get("tool", {"q": "hello"}) == "result"

    def test_different_args_different_keys(self):
        cache = ToolCache()
        cache.set("tool", {"q": "a"}, "result-a", ttl=60)
        cache.set("tool", {"q": "b"}, "result-b", ttl=60)
        assert cache.get("tool", {"q": "a"}) == "result-a"
        assert cache.get("tool", {"q": "b"}) == "result-b"

    def test_different_tools_different_keys(self):
        cache = ToolCache()
        cache.set("tool_a", {"q": "x"}, "a", ttl=60)
        cache.set("tool_b", {"q": "x"}, "b", ttl=60)
        assert cache.get("tool_a", {"q": "x"}) == "a"
        assert cache.get("tool_b", {"q": "x"}) == "b"

    def test_expired_entry_returns_none(self):
        cache = ToolCache()
        cache.set("tool", {"q": "x"}, "old", ttl=0)
        time.sleep(0.01)
        assert cache.get("tool", {"q": "x"}) is None

    def test_clear(self):
        cache = ToolCache()
        cache.set("tool", {"q": "x"}, "val", ttl=60)
        cache.clear()
        assert cache.get("tool", {"q": "x"}) is None

    def test_eviction_on_max_size(self):
        cache = ToolCache(max_size=2)
        cache.set("t", {"i": 1}, "v1", ttl=60)
        cache.set("t", {"i": 2}, "v2", ttl=60)
        cache.set("t", {"i": 3}, "v3", ttl=60)
        assert cache.get("t", {"i": 3}) == "v3"

    def test_eviction_removes_expired_first(self):
        cache = ToolCache(max_size=2)
        cache.set("t", {"i": 1}, "v1", ttl=0)
        time.sleep(0.01)
        cache.set("t", {"i": 2}, "v2", ttl=60)
        cache.set("t", {"i": 3}, "v3", ttl=60)
        assert cache.get("t", {"i": 1}) is None
        assert cache.get("t", {"i": 2}) == "v2"
        assert cache.get("t", {"i": 3}) == "v3"

    def test_key_is_deterministic_for_same_args(self):
        cache = ToolCache()
        k1 = cache._make_key("t", {"a": 1, "b": 2})
        k2 = cache._make_key("t", {"b": 2, "a": 1})
        assert k1 == k2
