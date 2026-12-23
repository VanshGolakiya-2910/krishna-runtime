"""TTL cache for tool results — thread-safe, bounded, key-hashed."""
from __future__ import annotations

import hashlib
import json
import time
from threading import Lock


class ToolCache:
    def __init__(self, max_size: int = 200):
        self._store: dict[str, tuple[str, float]] = {}
        self._max_size = max_size
        self._lock = Lock()

    def _make_key(self, tool_name: str, arguments: dict) -> str:
        arg_str = json.dumps(arguments, sort_keys=True)
        return f"{tool_name}:{hashlib.sha256(arg_str.encode()).hexdigest()[:16]}"

    def get(self, tool_name: str, arguments: dict) -> str | None:
        key = self._make_key(tool_name, arguments)
        with self._lock:
            entry = self._store.get(key)
            if entry is None:
                return None
            result, expires_at = entry
            if time.monotonic() > expires_at:
                del self._store[key]
                return None
            return result

    def set(self, tool_name: str, arguments: dict, result: str, ttl: int) -> None:
        key = self._make_key(tool_name, arguments)
        with self._lock:
            if key not in self._store and len(self._store) >= self._max_size:
                self._evict_expired()
                if len(self._store) >= self._max_size:
                    oldest_key = min(self._store, key=lambda k: self._store[k][1])
                    del self._store[oldest_key]
            self._store[key] = (result, time.monotonic() + ttl)

    def _evict_expired(self) -> None:
        now = time.monotonic()
        expired = [k for k, (_, exp) in self._store.items() if now > exp]
        for k in expired:
            del self._store[k]

    def clear(self) -> None:
        with self._lock:
            self._store.clear()
