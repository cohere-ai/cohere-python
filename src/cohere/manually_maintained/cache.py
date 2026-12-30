import threading
import time
import typing


class CacheMixin:
    # A simple in-memory cache with TTL (thread safe). This is used to cache tokenizers at the moment.
    _cache: typing.Dict[str, typing.Tuple[typing.Optional[float], typing.Any]] = dict()
    _cache_lock: threading.Lock = threading.Lock()

    def _cache_get(self, key: str) -> typing.Any:
        with self._cache_lock:
            val = self._cache.get(key)
            if val is None:
                return None
            expiry_timestamp, value = val
            if expiry_timestamp is None or expiry_timestamp > time.time():
                return value

            self._cache.pop(key, None)  # remove expired cache entry
            return None

    def _cache_set(self, key: str, value: typing.Any, ttl: typing.Optional[int] = 60 * 60) -> None:
        expiry_timestamp = None
        if ttl is not None:
            expiry_timestamp = time.time() + ttl
        with self._cache_lock:
            self._cache[key] = (expiry_timestamp, value)
