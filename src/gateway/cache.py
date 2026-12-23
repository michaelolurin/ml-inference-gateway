"""Normalized prompt/parameter cache with Redis and an in-memory LRU+TTL fallback.

Cache keys ignore stream flags, user ids, and request ids. Two requests that
would produce the same completion under greedy decoding hash to the same key.
Streaming responses are never stored: a cached SSE replay is more trouble than
it is worth, and most streaming clients want a live generation anyway.

Redis is best-effort. A timeout or connection error flips the cache to memory
for a short cooldown so a dead Redis does not add latency to every request.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import time
from collections import OrderedDict
from collections.abc import Callable
from typing import Any

from gateway.config import Settings
from gateway.models import ChatCompletionRequest, ChatCompletionResponse

logger = logging.getLogger("gateway.cache")

CACHE_KEY_FIELDS = (
    "model",
    "messages",
    "temperature",
    "top_p",
    "n",
    "stop",
    "max_tokens",
    "presence_penalty",
    "frequency_penalty",
    "seed",
)


def normalize_request(request: ChatCompletionRequest) -> dict[str, Any]:
    payload = request.model_dump(exclude_none=True)
    normalized: dict[str, Any] = {}
    for field in CACHE_KEY_FIELDS:
        if field in payload:
            normalized[field] = payload[field]
    return normalized


def cache_key(request: ChatCompletionRequest) -> str:
    canonical = json.dumps(normalize_request(request), sort_keys=True, separators=(",", ":"))
    digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    return f"gw:chat:{digest}"


class MemoryCache:
    """Async LRU with per-entry TTL. Used when Redis is disabled or down."""

    def __init__(
        self,
        max_entries: int,
        default_ttl: int,
        *,
        time_fn: Callable[[], float] | None = None,
    ) -> None:
        self.max_entries = max_entries
        self.default_ttl = default_ttl
        self._time = time_fn or time.monotonic
        self._data: OrderedDict[str, tuple[float, str]] = OrderedDict()
        self._lock = asyncio.Lock()

    async def get(self, key: str) -> str | None:
        async with self._lock:
            item = self._data.get(key)
            if item is None:
                return None
            expires_at, value = item
            if expires_at <= self._time():
                del self._data[key]
                return None
            self._data.move_to_end(key)
            return value

    async def set(self, key: str, value: str, ttl: int | None = None) -> None:
        ttl_seconds = self.default_ttl if ttl is None else ttl
        async with self._lock:
            expires_at = self._time() + max(0, ttl_seconds)
            self._data[key] = (expires_at, value)
            self._data.move_to_end(key)
            while len(self._data) > self.max_entries:
                self._data.popitem(last=False)

    async def clear(self) -> None:
        async with self._lock:
            self._data.clear()

    def __len__(self) -> int:
        return len(self._data)


class ResponseCache:
    def __init__(
        self,
        settings: Settings,
        *,
        time_fn: Callable[[], float] | None = None,
        redis_client: Any | None = None,
    ) -> None:
        self.settings = settings
        self._time = time_fn or time.monotonic
        self.memory = MemoryCache(
            settings.cache_max_entries,
            settings.cache_ttl_seconds,
            time_fn=self._time,
        )
        self._redis = redis_client
        self._redis_owned = redis_client is None
        self._redis_down_until = 0.0
        self.backend_name = "memory"

    async def connect(self) -> None:
        if not self.settings.redis_enabled:
            self.backend_name = "memory"
            return
        if self._redis is None:
            try:
                from redis.asyncio import Redis

                self._redis = Redis.from_url(
                    self.settings.redis_url,
                    socket_connect_timeout=self.settings.redis_connect_timeout_seconds,
                    socket_timeout=self.settings.redis_socket_timeout_seconds,
                    decode_responses=True,
                )
            except Exception as exc:
                logger.warning("redis client init failed, using memory cache: %s", exc)
                self._mark_redis_down()
                return
        try:
            await self._redis.ping()
            self.backend_name = "redis"
        except Exception as exc:
            logger.warning("redis ping failed, using memory cache: %s", exc)
            self._mark_redis_down()

    async def close(self) -> None:
        if self._redis is not None and self._redis_owned:
            try:
                await self._redis.aclose()
            except Exception:
                pass
        self._redis = None

    def should_bypass(self, request: ChatCompletionRequest, headers: dict[str, str]) -> bool:
        if not self.settings.cache_enabled:
            return True
        if request.stream:
            return True
        cache_control = headers.get("cache-control", "").lower()
        if "no-cache" in cache_control or "no-store" in cache_control:
            return True
        bypass = headers.get("x-cache-bypass", "").lower()
        if bypass in {"1", "true", "yes"}:
            return True
        return False

    async def get_response(self, request: ChatCompletionRequest) -> ChatCompletionResponse | None:
        raw = await self.get(cache_key(request))
        if raw is None:
            return None
        try:
            return ChatCompletionResponse.model_validate_json(raw)
        except Exception:
            logger.warning("dropping corrupt cache entry")
            return None

    async def set_response(
        self, request: ChatCompletionRequest, response: ChatCompletionResponse
    ) -> None:
        await self.set(cache_key(request), response.model_dump_json())

    async def get(self, key: str) -> str | None:
        if self._redis_available():
            try:
                value = await self._redis.get(key)
                if value is not None:
                    return value
            except Exception as exc:
                logger.warning("redis get failed, falling back to memory: %s", exc)
                self._mark_redis_down()
        return await self.memory.get(key)

    async def set(self, key: str, value: str, ttl: int | None = None) -> None:
        ttl_seconds = self.settings.cache_ttl_seconds if ttl is None else ttl
        await self.memory.set(key, value, ttl_seconds)
        if self._redis_available():
            try:
                await self._redis.set(key, value, ex=ttl_seconds)
            except Exception as exc:
                logger.warning("redis set failed, memory cache still updated: %s", exc)
                self._mark_redis_down()

    def _redis_available(self) -> bool:
        if not self.settings.redis_enabled or self._redis is None:
            return False
        if self._time() < self._redis_down_until:
            return False
        return True

    def _mark_redis_down(self) -> None:
        self.backend_name = "memory"
        self._redis_down_until = self._time() + self.settings.redis_retry_cooldown_seconds
