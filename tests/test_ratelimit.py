"""Token bucket admission, 429 metadata, refill, and key isolation."""

from __future__ import annotations

import pytest

from gateway.ratelimit import TokenBucketLimiter
from tests.conftest import make_settings


class FakeClock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


@pytest.mark.asyncio
async def test_burst_is_allowed_then_rejected() -> None:
    settings = make_settings(rate_limit_rpm=60, rate_limit_burst=3)
    limiter = TokenBucketLimiter(settings)
    results = [await limiter.hit("k1") for _ in range(3)]
    assert all(item.allowed for item in results)
    denied = await limiter.hit("k1")
    assert denied.allowed is False
    assert denied.retry_after >= 1
    headers = denied.headers()
    assert headers["X-RateLimit-Limit"] == "60"
    assert "Retry-After" in headers
    assert int(headers["X-RateLimit-Remaining"]) == 0


@pytest.mark.asyncio
async def test_tokens_refill_over_time() -> None:
    clock = FakeClock()
    settings = make_settings(rate_limit_rpm=60, rate_limit_burst=2)
    limiter = TokenBucketLimiter(settings, time_fn=clock)
    assert (await limiter.hit("k")).allowed
    assert (await limiter.hit("k")).allowed
    assert (await limiter.hit("k")).allowed is False
    # 60 rpm = 1 token per second
    clock.advance(1.0)
    again = await limiter.hit("k")
    assert again.allowed is True


@pytest.mark.asyncio
async def test_keys_are_isolated() -> None:
    settings = make_settings(rate_limit_rpm=60, rate_limit_burst=1)
    limiter = TokenBucketLimiter(settings)
    assert (await limiter.hit("alice")).allowed
    assert (await limiter.hit("alice")).allowed is False
    assert (await limiter.hit("bob")).allowed is True


@pytest.mark.asyncio
async def test_disabled_limiter_always_allows() -> None:
    settings = make_settings(rate_limit_enabled=False, rate_limit_burst=1)
    limiter = TokenBucketLimiter(settings)
    for _ in range(5):
        result = await limiter.hit("k")
        assert result.allowed is True
