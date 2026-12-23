"""Cost/latency-aware model router with primary + fallback chains."""

from __future__ import annotations

import time
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass

from gateway.circuit import CircuitBreaker
from gateway.config import BackendConfig, ModelRoute, Settings
from gateway.models import ChatCompletionChunk, ChatCompletionRequest
from gateway.providers.base import CompletionResult, Provider, ProviderError, StreamStats


class UnknownModelError(Exception):
    def __init__(self, model: str) -> None:
        super().__init__(f"unknown model: {model}")
        self.model = model


class NoBackendAvailableError(Exception):
    def __init__(self, model: str) -> None:
        super().__init__(f"no healthy backend for model: {model}")
        self.model = model


class AllBackendsFailedError(Exception):
    def __init__(self, model: str, last_error: Exception | None) -> None:
        detail = str(last_error) if last_error else "no backend accepted the request"
        super().__init__(f"all backends failed for {model}: {detail}")
        self.model = model
        self.last_error = last_error


@dataclass
class BackendRuntime:
    config: BackendConfig
    provider: Provider
    breaker: CircuitBreaker
    ewma_latency_ms: float = 50.0
    successes: int = 0
    failures: int = 0
    last_error: str | None = None

    def observe_latency(self, latency_seconds: float, alpha: float = 0.3) -> None:
        sample = max(0.0, latency_seconds * 1000.0)
        self.ewma_latency_ms = (alpha * sample) + ((1.0 - alpha) * self.ewma_latency_ms)

    def blended_cost(self) -> float:
        # Rank backends by a 1:3 input:output mix. Completion tokens dominate
        # spend on chat traffic, so they get the heavier weight.
        return (self.config.input_cost_per_million * 0.25) + (
            self.config.output_cost_per_million * 0.75
        )


class ModelRouter:
    def __init__(
        self,
        settings: Settings,
        providers: dict[str, Provider],
        *,
        time_fn: Callable[[], float] | None = None,
        on_fallback: Callable[[str, str, str], None] | None = None,
    ) -> None:
        self.settings = settings
        self._on_fallback = on_fallback
        self._routes = settings.route_map()
        self._backends: dict[str, BackendRuntime] = {}
        for backend in settings.backends:
            provider = providers[backend.name]
            breaker = CircuitBreaker(
                backend.name,
                failure_threshold=settings.circuit_failure_threshold,
                window_seconds=settings.circuit_window_seconds,
                recovery_seconds=settings.circuit_recovery_seconds,
                half_open_successes=settings.circuit_half_open_successes,
                time_fn=time_fn,
            )
            self._backends[backend.name] = BackendRuntime(
                config=backend, provider=provider, breaker=breaker
            )

    def known_models(self) -> list[str]:
        return sorted(self._routes)

    def backend_states(self) -> dict[str, str]:
        states: dict[str, str] = {}
        for name, runtime in self._backends.items():
            circuit = runtime.breaker.state.value
            health = "failing" if runtime.config.mock_fail else "ok"
            states[name] = f"{circuit}/{health}"
        return states

    def get_runtime(self, name: str) -> BackendRuntime:
        return self._backends[name]

    def candidates(self, model: str) -> list[BackendRuntime]:
        route = self._routes.get(model)
        if route is None:
            raise UnknownModelError(model)

        indexed: list[tuple[int, BackendRuntime]] = []
        for index, name in enumerate(route.backends):
            runtime = self._backends.get(name)
            if runtime is None:
                continue
            if runtime.config.models and model not in runtime.config.models:
                continue
            indexed.append((index, runtime))

        if not indexed:
            raise NoBackendAvailableError(model)
        return self._order(route, indexed)

    def _order(
        self, route: ModelRoute, candidates: list[tuple[int, BackendRuntime]]
    ) -> list[BackendRuntime]:
        strategy = route.strategy
        if strategy == "priority":
            ranked = sorted(
                candidates,
                key=lambda item: (item[1].config.priority, item[0]),
            )
        elif strategy == "cost":
            ranked = sorted(
                candidates,
                key=lambda item: (item[1].blended_cost(), item[1].config.priority, item[0]),
            )
        elif strategy == "latency":
            ranked = sorted(
                candidates,
                key=lambda item: (item[1].ewma_latency_ms, item[1].config.priority, item[0]),
            )
        else:
            costs = [item[1].blended_cost() for item in candidates]
            lats = [item[1].ewma_latency_ms for item in candidates]
            max_cost = max(costs) or 1.0
            max_lat = max(lats) or 1.0
            cost_w = self.settings.cost_weight
            lat_w = self.settings.latency_weight

            def balanced_key(item: tuple[int, BackendRuntime]) -> tuple[float, int, int]:
                runtime = item[1]
                cost_n = runtime.blended_cost() / max_cost
                lat_n = runtime.ewma_latency_ms / max_lat
                score = (cost_w * cost_n) + (lat_w * lat_n)
                return (score, runtime.config.priority, item[0])

            ranked = sorted(candidates, key=balanced_key)
        return [item[1] for item in ranked]

    def _note_fallback(self, model: str, primary: str, chosen: str) -> None:
        if self._on_fallback and primary != chosen:
            self._on_fallback(model, primary, chosen)

    async def complete(self, request: ChatCompletionRequest) -> CompletionResult:
        chain = self.candidates(request.model)
        last_error: Exception | None = None
        attempted = 0
        primary = chain[0].config.name

        for runtime in chain:
            if not await runtime.breaker.allow():
                continue

            attempted += 1
            if attempted > 1 or runtime.config.name != primary:
                self._note_fallback(request.model, primary, runtime.config.name)

            try:
                result = await runtime.provider.complete(request)
            except Exception as exc:
                runtime.failures += 1
                runtime.last_error = str(exc)
                await runtime.breaker.record_failure()
                last_error = exc
                if isinstance(exc, ProviderError) and not exc.retryable:
                    raise
                continue

            runtime.successes += 1
            runtime.last_error = None
            runtime.observe_latency(result.latency_seconds)
            await runtime.breaker.record_success()
            return result

        if attempted == 0:
            raise NoBackendAvailableError(request.model)
        raise AllBackendsFailedError(request.model, last_error)

    async def stream(
        self, request: ChatCompletionRequest, stats: StreamStats
    ) -> AsyncIterator[ChatCompletionChunk]:
        chain = self.candidates(request.model)
        last_error: Exception | None = None
        attempted = 0
        primary = chain[0].config.name

        for runtime in chain:
            if not await runtime.breaker.allow():
                continue

            attempted += 1
            if attempted > 1 or runtime.config.name != primary:
                self._note_fallback(request.model, primary, runtime.config.name)

            started = time.perf_counter()
            emitted = False
            try:
                async for chunk in runtime.provider.stream(request, stats):
                    emitted = True
                    yield chunk
            except Exception as exc:
                runtime.failures += 1
                runtime.last_error = str(exc)
                await runtime.breaker.record_failure()
                last_error = exc
                # Once bytes have gone to the client, failover would splice
                # two different completions into one SSE stream. Stop.
                if emitted:
                    raise
                if isinstance(exc, ProviderError) and not exc.retryable:
                    raise
                continue

            runtime.successes += 1
            runtime.last_error = None
            latency = stats.latency_seconds or (time.perf_counter() - started)
            runtime.observe_latency(latency)
            await runtime.breaker.record_success()
            stats.backend = runtime.config.name
            return

        if attempted == 0:
            raise NoBackendAvailableError(request.model)
        raise AllBackendsFailedError(request.model, last_error)
