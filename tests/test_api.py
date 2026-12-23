"""HTTP surface: auth, completions, cache headers, streaming, health, metrics."""

from __future__ import annotations

from fastapi.testclient import TestClient

from gateway.config import BackendConfig, ModelRoute
from gateway.main import create_app
from tests.conftest import CHAT_BODY, make_settings


def test_healthz(client: TestClient) -> None:
    response = client.get("/healthz")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert "version" in body
    assert "X-Request-ID" in response.headers


def test_readyz(client: TestClient) -> None:
    response = client.get("/readyz")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["cache"] == "memory"
    assert "mock-primary" in body["backends"]


def test_metrics_exposes_prometheus_series(
    client: TestClient, auth_headers: dict[str, str]
) -> None:
    client.post("/v1/chat/completions", json=CHAT_BODY, headers=auth_headers)
    response = client.get("/metrics")
    assert response.status_code == 200
    text = response.text
    assert "gateway_requests_total" in text
    assert "gateway_request_duration_seconds" in text
    assert "gateway_cache_hits_total" in text
    assert "gateway_tokens_total" in text


def test_models_requires_api_key(client: TestClient) -> None:
    denied = client.get("/v1/models")
    assert denied.status_code == 401
    allowed = client.get("/v1/models", headers={"Authorization": "Bearer test-key"})
    assert allowed.status_code == 200
    ids = {item["id"] for item in allowed.json()["data"]}
    assert "gpt-4o-mini" in ids


def test_chat_completion_primary_backend(
    client: TestClient, auth_headers: dict[str, str]
) -> None:
    response = client.post("/v1/chat/completions", json=CHAT_BODY, headers=auth_headers)
    assert response.status_code == 200
    body = response.json()
    assert body["object"] == "chat.completion"
    assert body["choices"][0]["message"]["role"] == "assistant"
    assert body["choices"][0]["message"]["content"].startswith("mock:mock-primary:")
    assert response.headers["X-Gateway-Backend"] == "mock-primary"
    assert response.headers["X-Cache"] == "MISS"
    assert "X-RateLimit-Limit" in response.headers


def test_cache_hit_and_bypass(client: TestClient, auth_headers: dict[str, str]) -> None:
    first = client.post("/v1/chat/completions", json=CHAT_BODY, headers=auth_headers)
    assert first.headers["X-Cache"] == "MISS"
    second = client.post("/v1/chat/completions", json=CHAT_BODY, headers=auth_headers)
    assert second.status_code == 200
    assert second.headers["X-Cache"] == "HIT"
    assert second.json()["id"] == first.json()["id"]

    bypass_headers = {**auth_headers, "X-Cache-Bypass": "1"}
    bypassed = client.post("/v1/chat/completions", json=CHAT_BODY, headers=bypass_headers)
    assert bypassed.headers["X-Cache"] == "BYPASS"


def test_unknown_model_returns_404(client: TestClient, auth_headers: dict[str, str]) -> None:
    body = {**CHAT_BODY, "model": "no-such-model"}
    response = client.post("/v1/chat/completions", json=body, headers=auth_headers)
    assert response.status_code == 404
    assert response.json()["error"]["code"] == "model_not_found"


def test_streaming_sse(client: TestClient, auth_headers: dict[str, str]) -> None:
    body = {**CHAT_BODY, "stream": True}
    with client.stream(
        "POST", "/v1/chat/completions", json=body, headers=auth_headers
    ) as response:
        assert response.status_code == 200
        assert response.headers["content-type"].startswith("text/event-stream")
        assert response.headers["X-Cache"] == "BYPASS"
        payload = "".join(response.iter_text())
    assert "data: " in payload
    assert "chat.completion.chunk" in payload
    assert "data: [DONE]" in payload


def test_rate_limit_returns_429() -> None:
    settings = make_settings(rate_limit_burst=2, rate_limit_rpm=60, cache_enabled=False)
    app = create_app(settings)
    headers = {"Authorization": "Bearer test-key"}
    with TestClient(app) as client:
        first = client.post("/v1/chat/completions", json=CHAT_BODY, headers=headers)
        second = client.post("/v1/chat/completions", json=CHAT_BODY, headers=headers)
        assert first.status_code == 200
        assert second.status_code == 200
        denied = client.post("/v1/chat/completions", json=CHAT_BODY, headers=headers)
        assert denied.status_code == 429
        assert denied.headers["Retry-After"]
        assert denied.json()["error"]["code"] == "rate_limit_exceeded"


def test_failover_when_primary_mock_fails() -> None:
    settings = make_settings(
        backends=[
            BackendConfig(
                name="mock-primary",
                kind="mock",
                base_url="mock://primary",
                models=["gpt-4o-mini"],
                mock_fail=True,
                priority=10,
            ),
            BackendConfig(
                name="mock-fallback",
                kind="mock",
                base_url="mock://fallback",
                models=["gpt-4o-mini"],
                priority=50,
            ),
        ],
        routes=[
            ModelRoute(
                model="gpt-4o-mini",
                backends=["mock-primary", "mock-fallback"],
                strategy="priority",
            )
        ],
        cache_enabled=False,
        rate_limit_enabled=False,
    )
    app = create_app(settings)
    with TestClient(app) as client:
        response = client.post(
            "/v1/chat/completions",
            json=CHAT_BODY,
            headers={"Authorization": "Bearer test-key"},
        )
    assert response.status_code == 200
    assert response.headers["X-Gateway-Backend"] == "mock-fallback"
    assert "mock-fallback" in response.json()["choices"][0]["message"]["content"]


def test_invalid_api_key(client: TestClient) -> None:
    response = client.post(
        "/v1/chat/completions",
        json=CHAT_BODY,
        headers={"Authorization": "Bearer wrong"},
    )
    assert response.status_code == 401
