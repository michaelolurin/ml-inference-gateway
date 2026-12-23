"""Prometheus metrics for the gateway process."""

from __future__ import annotations

from prometheus_client import CONTENT_TYPE_LATEST, Counter, Histogram, generate_latest

REQUESTS = Counter(
    "gateway_requests_total",
    "HTTP requests handled by the gateway",
    ["method", "path", "status"],
)

REQUEST_DURATION = Histogram(
    "gateway_request_duration_seconds",
    "End-to-end request latency in seconds",
    ["path"],
    buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0, 60.0),
)

CACHE_HITS = Counter(
    "gateway_cache_hits_total",
    "Chat completion responses served from cache",
)

CACHE_MISSES = Counter(
    "gateway_cache_misses_total",
    "Chat completion cache lookups that missed",
)

PROVIDER_FALLBACKS = Counter(
    "gateway_provider_fallbacks_total",
    "Requests that left the primary backend for a fallback",
    ["model", "primary", "fallback"],
)

TOKENS = Counter(
    "gateway_tokens_total",
    "Tokens reported or estimated for completed requests",
    ["direction", "model"],
)


def observe_request(method: str, path: str, status: int, duration_seconds: float) -> None:
    REQUESTS.labels(method=method, path=path, status=str(status)).inc()
    REQUEST_DURATION.labels(path=path).observe(duration_seconds)


def observe_tokens(model: str, prompt_tokens: int, completion_tokens: int) -> None:
    if prompt_tokens:
        TOKENS.labels(direction="prompt", model=model).inc(prompt_tokens)
    if completion_tokens:
        TOKENS.labels(direction="completion", model=model).inc(completion_tokens)


def observe_fallback(model: str, primary: str, fallback: str) -> None:
    PROVIDER_FALLBACKS.labels(model=model, primary=primary, fallback=fallback).inc()


def render_metrics() -> tuple[bytes, str]:
    return generate_latest(), CONTENT_TYPE_LATEST
