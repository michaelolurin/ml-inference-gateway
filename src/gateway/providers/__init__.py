"""Upstream provider implementations."""

from gateway.config import BackendConfig
from gateway.providers.base import CompletionResult, Provider, ProviderError, StreamStats
from gateway.providers.mock import MockProvider
from gateway.providers.openai_compat import OpenAICompatProvider


def build_provider(
    backend: BackendConfig,
    *,
    connect_timeout_seconds: float = 5.0,
) -> Provider:
    if backend.kind == "mock" or backend.base_url.startswith("mock://"):
        return MockProvider(
            backend.name,
            fail=backend.mock_fail,
            latency_ms=backend.mock_latency_ms,
        )
    return OpenAICompatProvider(
        backend.name,
        backend.base_url,
        api_key=backend.api_key,
        timeout_seconds=backend.timeout_seconds,
        connect_timeout_seconds=connect_timeout_seconds,
    )


__all__ = [
    "CompletionResult",
    "MockProvider",
    "OpenAICompatProvider",
    "Provider",
    "ProviderError",
    "StreamStats",
    "build_provider",
]
