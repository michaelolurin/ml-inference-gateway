"""Cache key normalization, hit/miss, TTL, bypass, and memory fallback."""

from __future__ import annotations

import pytest

from gateway.cache import MemoryCache, ResponseCache, cache_key, normalize_request
from gateway.models import (
    ChatCompletionChoice,
    ChatCompletionRequest,
    ChatCompletionResponse,
    ChatMessage,
    Usage,
)
from tests.conftest import make_settings


class FakeClock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


def _req(**kwargs: object) -> ChatCompletionRequest:
    body = {
        "model": "gpt-4o-mini",
        "messages": [ChatMessage(role="user", content="same prompt")],
        "temperature": 0,
        "max_tokens": 16,
    }
    body.update(kwargs)
    return ChatCompletionRequest(**body)  # type: ignore[arg-type]


def _response(text: str = "cached") -> ChatCompletionResponse:
    return ChatCompletionResponse(
        id="chatcmpl-cache",
        created=1,
        model="gpt-4o-mini",
        choices=[
            ChatCompletionChoice(
                index=0,
                message=ChatMessage(role="assistant", content=text),
            )
        ],
        usage=Usage(prompt_tokens=2, completion_tokens=1, total_tokens=3),
    )


def test_cache_key_ignores_stream_and_user() -> None:
    a = _req(stream=False, user="alice")
    b = _req(stream=True, user="bob")
    assert cache_key(a) == cache_key(b)
    fields = normalize_request(a)
    assert "stream" not in fields
    assert "user" not in fields


def test_cache_key_changes_with_prompt_or_params() -> None:
    base = cache_key(_req())
    assert cache_key(_req(messages=[ChatMessage(role="user", content="other")])) != base
    assert cache_key(_req(temperature=0.7)) != base
    assert cache_key(_req(max_tokens=32)) != base


@pytest.mark.asyncio
async def test_memory_cache_hit_and_miss() -> None:
    cache = MemoryCache(max_entries=4, default_ttl=30)
    assert await cache.get("missing") is None
    await cache.set("k", "v")
    assert await cache.get("k") == "v"


@pytest.mark.asyncio
async def test_memory_cache_ttl_expiry() -> None:
    clock = FakeClock()
    cache = MemoryCache(max_entries=4, default_ttl=5, time_fn=clock)
    await cache.set("k", "v", ttl=5)
    clock.advance(4.9)
    assert await cache.get("k") == "v"
    clock.advance(0.2)
    assert await cache.get("k") is None


@pytest.mark.asyncio
async def test_memory_cache_lru_eviction() -> None:
    cache = MemoryCache(max_entries=2, default_ttl=30)
    await cache.set("a", "1")
    await cache.set("b", "2")
    await cache.get("a")
    await cache.set("c", "3")
    assert await cache.get("b") is None
    assert await cache.get("a") == "1"
    assert await cache.get("c") == "3"


@pytest.mark.asyncio
async def test_response_cache_round_trip_without_redis() -> None:
    settings = make_settings(redis_enabled=False)
    cache = ResponseCache(settings)
    await cache.connect()
    request = _req()
    assert await cache.get_response(request) is None
    await cache.set_response(request, _response("hello"))
    hit = await cache.get_response(request)
    assert hit is not None
    assert hit.choices[0].message.content == "hello"
    assert cache.backend_name == "memory"


@pytest.mark.asyncio
async def test_bypass_for_stream_and_headers() -> None:
    cache = ResponseCache(make_settings())
    assert cache.should_bypass(_req(stream=True), {}) is True
    assert cache.should_bypass(_req(), {"cache-control": "no-cache"}) is True
    assert cache.should_bypass(_req(), {"x-cache-bypass": "1"}) is True
    assert cache.should_bypass(_req(), {}) is False


class BrokenRedis:
    async def ping(self) -> None:
        raise ConnectionError("redis down")

    async def get(self, key: str) -> str | None:
        raise ConnectionError("redis down")

    async def set(self, key: str, value: str, ex: int | None = None) -> None:
        raise ConnectionError("redis down")

    async def aclose(self) -> None:
        return None


@pytest.mark.asyncio
async def test_redis_unavailable_falls_back_to_memory() -> None:
    settings = make_settings(redis_enabled=True, redis_retry_cooldown_seconds=30)
    cache = ResponseCache(settings, redis_client=BrokenRedis())
    await cache.connect()
    assert cache.backend_name == "memory"
    request = _req()
    await cache.set_response(request, _response("from-memory"))
    hit = await cache.get_response(request)
    assert hit is not None
    assert hit.choices[0].message.content == "from-memory"
