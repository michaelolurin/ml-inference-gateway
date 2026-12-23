"""Router selection, failover, and circuit breaker recovery."""

from __future__ import annotations

import pytest

from gateway.circuit import CircuitBreaker, CircuitState
from gateway.models import ChatCompletionRequest, ChatMessage
from gateway.providers.mock import MockProvider
from gateway.router import AllBackendsFailedError, ModelRouter, UnknownModelError
from tests.conftest import make_settings


class FakeClock:
    def __init__(self, start: float = 1000.0) -> None:
        self.now = start

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


def _request(model: str = "gpt-4o-mini") -> ChatCompletionRequest:
    return ChatCompletionRequest(
        model=model,
        messages=[ChatMessage(role="user", content="route me")],
        temperature=0,
    )


def _router(
    *,
    primary_fail: bool = False,
    fallback_fail: bool = False,
    clock: FakeClock | None = None,
    fallbacks: list[tuple[str, str, str]] | None = None,
) -> tuple[ModelRouter, MockProvider, MockProvider]:
    settings = make_settings()
    primary = MockProvider("mock-primary", fail=primary_fail)
    fallback = MockProvider("mock-fallback", fail=fallback_fail)
    recorded = fallbacks if fallbacks is not None else []

    def on_fallback(model: str, src: str, dst: str) -> None:
        recorded.append((model, src, dst))

    router = ModelRouter(
        settings,
        {"mock-primary": primary, "mock-fallback": fallback},
        time_fn=clock,
        on_fallback=on_fallback,
    )
    return router, primary, fallback


@pytest.mark.asyncio
async def test_routes_to_primary_when_healthy() -> None:
    router, primary, fallback = _router()
    result = await router.complete(_request())
    assert result.backend == "mock-primary"
    assert primary.calls == 1
    assert fallback.calls == 0
    assert "mock-primary" in (result.response.choices[0].message.content or "")


@pytest.mark.asyncio
async def test_unknown_model_raises() -> None:
    router, _, _ = _router()
    with pytest.raises(UnknownModelError):
        await router.complete(_request("does-not-exist"))


@pytest.mark.asyncio
async def test_failover_to_fallback_when_primary_errors() -> None:
    seen: list[tuple[str, str, str]] = []
    router, primary, fallback = _router(primary_fail=True, fallbacks=seen)
    result = await router.complete(_request())
    assert result.backend == "mock-fallback"
    assert primary.calls == 1
    assert fallback.calls == 1
    assert seen == [("gpt-4o-mini", "mock-primary", "mock-fallback")]


@pytest.mark.asyncio
async def test_all_backends_failed() -> None:
    router, _, _ = _router(primary_fail=True, fallback_fail=True)
    with pytest.raises(AllBackendsFailedError):
        await router.complete(_request())


@pytest.mark.asyncio
async def test_circuit_trips_and_skips_primary() -> None:
    clock = FakeClock()
    router, primary, fallback = _router(primary_fail=True, clock=clock)
    # Threshold is 3. Each complete() records one primary failure then failovers.
    for _ in range(3):
        result = await router.complete(_request())
        assert result.backend == "mock-fallback"

    breaker = router.get_runtime("mock-primary").breaker
    assert breaker.state == CircuitState.OPEN
    primary_calls_after_trip = primary.calls

    result = await router.complete(_request())
    assert result.backend == "mock-fallback"
    assert primary.calls == primary_calls_after_trip
    assert fallback.calls == 4


@pytest.mark.asyncio
async def test_half_open_recovers_after_success() -> None:
    clock = FakeClock()
    router, primary, fallback = _router(primary_fail=True, clock=clock)
    for _ in range(3):
        await router.complete(_request())
    assert router.get_runtime("mock-primary").breaker.state == CircuitState.OPEN

    clock.advance(10.0)
    primary.set_fail(False)

    result = await router.complete(_request())
    assert result.backend == "mock-primary"
    # half_open_successes=1 so one good probe closes the circuit
    assert router.get_runtime("mock-primary").breaker.state == CircuitState.CLOSED
    assert fallback.calls == 3


@pytest.mark.asyncio
async def test_half_open_failure_reopens_circuit() -> None:
    clock = FakeClock()
    router, primary, _ = _router(primary_fail=True, clock=clock)
    for _ in range(3):
        await router.complete(_request())

    clock.advance(10.0)
    # still failing: probe should fail and circuit should open again
    result = await router.complete(_request())
    assert result.backend == "mock-fallback"
    assert router.get_runtime("mock-primary").breaker.state == CircuitState.OPEN


@pytest.mark.asyncio
async def test_sliding_window_expires_old_failures() -> None:
    clock = FakeClock()
    breaker = CircuitBreaker(
        "b",
        failure_threshold=3,
        window_seconds=5.0,
        recovery_seconds=10.0,
        time_fn=clock,
    )
    await breaker.record_failure()
    await breaker.record_failure()
    clock.advance(6.0)
    await breaker.record_failure()
    assert breaker.state == CircuitState.CLOSED
    await breaker.record_failure()
    await breaker.record_failure()
    assert breaker.state == CircuitState.OPEN


@pytest.mark.asyncio
async def test_cost_strategy_prefers_cheaper_backend() -> None:
    settings = make_settings()
    settings.routes[0].strategy = "cost"
    # Make fallback cheaper so cost strategy should pick it first.
    settings.backends[1].input_cost_per_million = 0.01
    settings.backends[1].output_cost_per_million = 0.01
    primary = MockProvider("mock-primary")
    fallback = MockProvider("mock-fallback")
    router = ModelRouter(
        settings,
        {"mock-primary": primary, "mock-fallback": fallback},
    )
    result = await router.complete(_request())
    assert result.backend == "mock-fallback"
    assert fallback.calls == 1
    assert primary.calls == 0
