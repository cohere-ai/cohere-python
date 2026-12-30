"""Regression tests for CacheMixin thread safety and concurrent expiry (#870)."""

import threading

from cohere.manually_maintained.cache import CacheMixin


class _DummyCached(CacheMixin):
    def __init__(self) -> None:
        self._cache = {}
        self._cache_lock = threading.Lock()


def test_cache_get_set_and_ttl_expiry() -> None:
    obj = _DummyCached()
    obj._cache_set("k", "v", ttl=60)
    assert obj._cache_get("k") == "v"

    obj._cache_set("expired", "old", ttl=-1)
    assert obj._cache_get("expired") is None
    assert "expired" not in obj._cache

    obj._cache_set("forever", "stay", ttl=None)
    assert obj._cache_get("forever") == "stay"


def test_cache_concurrent_expiry_does_not_raise_key_error() -> None:
    obj = _DummyCached()
    errors: list[Exception] = []
    barrier = threading.Barrier(8)

    def worker() -> None:
        try:
            for i in range(100):
                key = f"k-{i}"
                obj._cache_set(key, i, ttl=-1)
                barrier.wait()
                obj._cache_get(key)
        except Exception as exc:
            errors.append(exc)

    threads = [threading.Thread(target=worker) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert not errors
