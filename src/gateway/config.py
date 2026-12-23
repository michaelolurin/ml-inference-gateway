"""Runtime configuration loaded from environment variables and optional .env."""

from __future__ import annotations

import json
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class BackendConfig(BaseModel):
    """One upstream model server.

    `kind=mock` stays in-process and is the default for local work.
    `kind=openai` talks HTTP to any OpenAI-compatible /v1 endpoint
    (OpenAI, vLLM, TGI with the OpenAI adapter, Ollama).
    """

    name: str
    kind: Literal["openai", "mock"] = "openai"
    base_url: str
    api_key: str = ""
    models: list[str] = Field(default_factory=list)
    timeout_seconds: float = 30.0
    input_cost_per_million: float = 0.0
    output_cost_per_million: float = 0.0
    priority: int = 100
    mock_fail: bool = False
    mock_latency_ms: float = 0.0


class ModelRoute(BaseModel):
    """Ordered backend chain for a public model id.

    `backends[0]` is the primary. Later entries are fallbacks used when the
    primary errors or its circuit is open. `strategy` controls how eligible
    backends are ordered before the first attempt:
      - priority: keep the listed order
      - cost: cheapest estimated token cost first
      - latency: lowest EWMA latency first
      - balanced: mix of cost and recent latency, listed order as tie-break
    """

    model: str
    backends: list[str]
    strategy: Literal["priority", "cost", "latency", "balanced"] = "priority"


def default_backends() -> list[BackendConfig]:
    return [
        BackendConfig(
            name="mock-primary",
            kind="mock",
            base_url="mock://primary",
            models=["gpt-4o-mini", "gpt-4o", "local-small"],
            timeout_seconds=10.0,
            input_cost_per_million=0.15,
            output_cost_per_million=0.60,
            priority=10,
        ),
        BackendConfig(
            name="mock-fallback",
            kind="mock",
            base_url="mock://fallback",
            models=["gpt-4o-mini", "gpt-4o", "local-small"],
            timeout_seconds=10.0,
            input_cost_per_million=0.50,
            output_cost_per_million=1.50,
            priority=50,
        ),
    ]


def default_routes() -> list[ModelRoute]:
    models = ["gpt-4o-mini", "gpt-4o", "local-small"]
    return [
        ModelRoute(model=name, backends=["mock-primary", "mock-fallback"], strategy="priority")
        for name in models
    ]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="GATEWAY_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    host: str = "0.0.0.0"
    port: int = 8080
    log_level: str = "INFO"

    api_keys: str = "dev-local-key"
    require_api_key: bool = True

    redis_enabled: bool = True
    redis_url: str = "redis://localhost:6379/0"
    redis_connect_timeout_seconds: float = 0.25
    redis_socket_timeout_seconds: float = 0.25
    redis_retry_cooldown_seconds: float = 5.0

    cache_enabled: bool = True
    cache_ttl_seconds: int = 300
    cache_max_entries: int = 2048

    rate_limit_enabled: bool = True
    rate_limit_rpm: int = 120
    rate_limit_burst: int = 30

    circuit_failure_threshold: int = 5
    circuit_window_seconds: float = 30.0
    circuit_recovery_seconds: float = 15.0
    circuit_half_open_successes: int = 2

    request_timeout_seconds: float = 60.0
    connect_timeout_seconds: float = 5.0

    cost_weight: float = 0.55
    latency_weight: float = 0.45

    backends: list[BackendConfig] = Field(default_factory=default_backends)
    routes: list[ModelRoute] = Field(default_factory=default_routes)

    @field_validator("backends", "routes", mode="before")
    @classmethod
    def parse_json_list(cls, value: Any) -> Any:
        if isinstance(value, str):
            value = value.strip()
            if not value:
                return []
            return json.loads(value)
        return value

    @property
    def api_key_set(self) -> set[str]:
        return {key.strip() for key in self.api_keys.split(",") if key.strip()}

    def backend_map(self) -> dict[str, BackendConfig]:
        return {backend.name: backend for backend in self.backends}

    def route_map(self) -> dict[str, ModelRoute]:
        return {route.model: route for route in self.routes}


def load_settings(**overrides: Any) -> Settings:
    if overrides:
        return Settings(**overrides)
    return Settings()
