"""Per-backend sliding-window circuit breaker.

States:
  closed    - traffic flows; failures inside the window are counted
  open      - traffic is rejected until recovery_seconds elapse
  half_open - a limited number of probes are allowed; success closes,
              any failure re-opens

The breaker is process-local. With N gateway replicas each one learns
backend health independently, which is acceptable for a first cut and
avoids a Redis round trip on every request.
"""

from __future__ import annotations

import asyncio
import time
from collections import deque
from collections.abc import Callable
from enum import StrEnum


class CircuitState(StrEnum):
    CLOSED = "closed"
    OPEN = "open"
    HALF_OPEN = "half_open"


class CircuitBreaker:
    def __init__(
        self,
        name: str,
        *,
        failure_threshold: int = 5,
        window_seconds: float = 30.0,
        recovery_seconds: float = 15.0,
        half_open_successes: int = 2,
        time_fn: Callable[[], float] | None = None,
    ) -> None:
        self.name = name
        self.failure_threshold = failure_threshold
        self.window_seconds = window_seconds
        self.recovery_seconds = recovery_seconds
        self.half_open_successes = half_open_successes
        self._time = time_fn or time.monotonic
        self._state = CircuitState.CLOSED
        self._failures: deque[float] = deque()
        self._opened_at: float | None = None
        self._half_open_ok = 0
        self._probe_in_flight = False
        self._lock = asyncio.Lock()

    @property
    def state(self) -> CircuitState:
        return self._state

    def snapshot(self) -> dict[str, str | int | float | None]:
        return {
            "name": self.name,
            "state": self._state.value,
            "failures_in_window": len(self._failures),
            "opened_at": self._opened_at,
        }

    async def allow(self) -> bool:
        async with self._lock:
            now = self._time()
            self._maybe_half_open(now)
            if self._state == CircuitState.CLOSED:
                return True
            if self._state == CircuitState.OPEN:
                return False
            # half-open: admit one probe at a time so a recovering backend
            # is not stampeded by the waiting queue.
            if self._probe_in_flight:
                return False
            self._probe_in_flight = True
            return True

    async def record_success(self) -> None:
        async with self._lock:
            if self._state == CircuitState.HALF_OPEN:
                self._probe_in_flight = False
                self._half_open_ok += 1
                if self._half_open_ok >= self.half_open_successes:
                    self._close()
                return
            if self._state == CircuitState.CLOSED:
                # A success does not wipe the window. The window is time-based
                # so a flapping backend still trips if failures keep arriving.
                self._trim(self._time())

    async def record_failure(self) -> None:
        async with self._lock:
            now = self._time()
            if self._state == CircuitState.HALF_OPEN:
                self._probe_in_flight = False
                self._trip(now)
                return
            self._failures.append(now)
            self._trim(now)
            if len(self._failures) >= self.failure_threshold:
                self._trip(now)

    async def force_open(self) -> None:
        async with self._lock:
            self._trip(self._time())

    def _maybe_half_open(self, now: float) -> None:
        if self._state != CircuitState.OPEN or self._opened_at is None:
            return
        if now - self._opened_at >= self.recovery_seconds:
            self._state = CircuitState.HALF_OPEN
            self._half_open_ok = 0
            self._probe_in_flight = False

    def _trim(self, now: float) -> None:
        cutoff = now - self.window_seconds
        while self._failures and self._failures[0] < cutoff:
            self._failures.popleft()

    def _trip(self, now: float) -> None:
        self._state = CircuitState.OPEN
        self._opened_at = now
        self._half_open_ok = 0
        self._probe_in_flight = False
        self._failures.clear()

    def _close(self) -> None:
        self._state = CircuitState.CLOSED
        self._opened_at = None
        self._half_open_ok = 0
        self._probe_in_flight = False
        self._failures.clear()
