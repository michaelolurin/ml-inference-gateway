"""Shared fixtures. Redis stays off so the suite runs without a broker."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from gateway.config import BackendConfig, ModelRoute, Settings
from gateway.main import create_app


def make_settings(**overrides: object) -> Settings:
    defaults: dict[str, object] = {
        "_env_file": None,
        "redis_enabled": False,
        "require_api_key": True,
        "api_keys": "test-key",
        "cache_enabled": True,
        "cache_ttl_seconds": 60,
        "cache_max_entries": 32,
        "rate_limit_enabled": True,
        "rate_limit_rpm": 60,
        "rate_limit_burst": 8,
        "circuit_failure_threshold": 3,
        "circuit_window_seconds": 30.0,
        "circuit_recovery_seconds": 10.0,
        "circuit_half_open_successes": 1,
        "log_level": "WARNING",
        "backends": [
            BackendConfig(
                name="mock-primary",
                kind="mock",
                base_url="mock://primary",
                models=["gpt-4o-mini", "gpt-4o", "local-small"],
                input_cost_per_million=0.15,
                output_cost_per_million=0.60,
                priority=10,
            ),
            BackendConfig(
                name="mock-fallback",
                kind="mock",
                base_url="mock://fallback",
                models=["gpt-4o-mini", "gpt-4o", "local-small"],
                input_cost_per_million=0.50,
                output_cost_per_million=1.50,
                priority=50,
            ),
        ],
        "routes": [
            ModelRoute(
                model="gpt-4o-mini",
                backends=["mock-primary", "mock-fallback"],
                strategy="priority",
            ),
            ModelRoute(
                model="gpt-4o",
                backends=["mock-primary", "mock-fallback"],
                strategy="priority",
            ),
            ModelRoute(
                model="local-small",
                backends=["mock-primary", "mock-fallback"],
                strategy="balanced",
            ),
        ],
    }
    defaults.update(overrides)
    return Settings(**defaults)  # type: ignore[arg-type]


@pytest.fixture
def settings() -> Settings:
    return make_settings()


@pytest.fixture
def app(settings: Settings):
    return create_app(settings)


@pytest.fixture
def client(app) -> TestClient:
    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture
def auth_headers() -> dict[str, str]:
    return {"Authorization": "Bearer test-key"}


CHAT_BODY = {
    "model": "gpt-4o-mini",
    "messages": [{"role": "user", "content": "ping"}],
    "temperature": 0,
}
