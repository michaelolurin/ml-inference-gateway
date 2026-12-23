"""Per-API-key token bucket rate limiter.

In-memory by default. That is enough for a single replica and for local
dev. With HPA the effective limit becomes `replicas * rpm` unless a shared
store is added later. The limiter still protects a single process from a
runaway client, which is the failure mode that takes a box down first.

Headers follow the common draft:
  X-RateLimit-Limit, X-RateLimit-Remaining, X-RateLimit-Reset
Rejected requests also get Retry-After and HTTP 429.
"""

from __future__ import annotations

import asyncio
import math
import time
from collections.abc import Callable
from dataclasses import dataclass

from gateway.config import Settings


@dataclass
class RateLimitResult:
    allowed: bool
    limit: int
    remaining: int
    reset_seconds: int
    retry_after: int

    def headers(self) -> dict[str, str]:
        headers = {
            "X-RateLimit-Limit": str(self.limit),
            "X-RateLimit-Remaining": str(max(0, self.remaining)),
            "X-RateLimit-Reset": str(self.reset_seconds),
        }
        if not self.allowed:
            headers["Retry-After"] = str(max(1, self.retry_after))
        return headers


@dataclass
class _Bucket:
    tokens: float
    updated_at: float


class TokenBucketLimiter:
    def __init__(
        self,
        settings: Settings,
        *,
        time_fn: Callable[[], float] | None = None,
    ) -> None:
        self.settings = settings
        self._time = time_fn or time.monotonic
        self.capacity = float(max(1, settings.rate_limit_burst))
        self.refill_per_second = max(settings.rate_limit_rpm, 1) / 60.0
        self._buckets: dict[str, _Bucket] = {}
        self._lock = asyncio.Lock()

    async def hit(self, key: str, cost: float = 1.0) -> RateLimitResult:
        if not self.settings.rate_limit_enabled:
            return RateLimitResult(
                allowed=True,
                limit=self.settings.rate_limit_rpm,
                remaining=self.settings.rate_limit_burst,
                reset_seconds=0,
                retry_after=0,
            )

        async with self._lock:
            now = self._time()
            bucket = self._buckets.get(key)
            if bucket is None:
                bucket = _Bucket(tokens=self.capacity, updated_at=now)
                self._buckets[key] = bucket
            else:
                elapsed = max(0.0, now - bucket.updated_at)
                bucket.tokens = min(self.capacity, bucket.tokens + elapsed * self.refill_per_second)
                bucket.updated_at = now

            if bucket.tokens >= cost:
                bucket.tokens -= cost
                allowed = True
                retry_after = 0
            else:
                allowed = False
                deficit = cost - bucket.tokens
                retry_after = max(1, math.ceil(deficit / self.refill_per_second))

            remaining = int(bucket.tokens)
            # Seconds until the bucket is full again, used as Reset.
            missing = self.capacity - bucket.tokens
            reset_seconds = (
                0 if missing <= 0 else max(1, math.ceil(missing / self.refill_per_second))
            )
            return RateLimitResult(
                allowed=allowed,
                limit=self.settings.rate_limit_rpm,
                remaining=remaining,
                reset_seconds=reset_seconds,
                retry_after=retry_after,
            )

    async def reset(self, key: str | None = None) -> None:
        async with self._lock:
            if key is None:
                self._buckets.clear()
            else:
                self._buckets.pop(key, None)
