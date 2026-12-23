"""HTTP client for OpenAI-compatible chat completion servers."""

from __future__ import annotations

import json
import time
from collections.abc import AsyncIterator
from typing import Any

import httpx

from gateway.models import (
    ChatCompletionChunk,
    ChatCompletionRequest,
    ChatCompletionResponse,
    Usage,
)
from gateway.providers.base import CompletionResult, Provider, ProviderError, StreamStats
from gateway.providers.mock import estimate_tokens, message_text


def normalize_base_url(base_url: str) -> str:
    base = base_url.rstrip("/")
    if base.endswith("/v1"):
        return base
    return f"{base}/v1"


class OpenAICompatProvider(Provider):
    def __init__(
        self,
        name: str,
        base_url: str,
        *,
        api_key: str = "",
        timeout_seconds: float = 30.0,
        connect_timeout_seconds: float = 5.0,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self.name = name
        self.base_url = normalize_base_url(base_url)
        self.api_key = api_key
        self.timeout_seconds = timeout_seconds
        self._owns_client = client is None
        timeout = httpx.Timeout(timeout_seconds, connect=connect_timeout_seconds)
        self._client = client or httpx.AsyncClient(timeout=timeout)

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        return headers

    def _payload(self, request: ChatCompletionRequest, *, stream: bool) -> dict[str, Any]:
        payload = request.model_dump(exclude_none=True)
        payload["stream"] = stream
        if stream:
            # Ask servers that support it to emit a final usage chunk.
            payload.setdefault("stream_options", {"include_usage": True})
        return payload

    async def complete(self, request: ChatCompletionRequest) -> CompletionResult:
        started = time.perf_counter()
        url = f"{self.base_url}/chat/completions"
        try:
            response = await self._client.post(
                url, headers=self._headers(), json=self._payload(request, stream=False)
            )
        except httpx.TimeoutException as exc:
            raise ProviderError(
                f"{self.name} timed out",
                status_code=504,
                retryable=True,
                backend=self.name,
            ) from exc
        except httpx.HTTPError as exc:
            raise ProviderError(
                f"{self.name} transport error: {exc}",
                retryable=True,
                backend=self.name,
            ) from exc

        if response.status_code >= 400:
            raise ProviderError(
                f"{self.name} returned HTTP {response.status_code}: {response.text[:300]}",
                status_code=response.status_code,
                retryable=response.status_code >= 500 or response.status_code == 429,
                backend=self.name,
            )

        try:
            parsed = ChatCompletionResponse.model_validate(response.json())
        except Exception as exc:
            raise ProviderError(
                f"{self.name} returned a non-OpenAI payload",
                status_code=502,
                retryable=True,
                backend=self.name,
            ) from exc

        usage = parsed.usage or Usage()
        prompt_tokens = usage.prompt_tokens or estimate_tokens(message_text(request))
        completion_text = ""
        if parsed.choices and isinstance(parsed.choices[0].message.content, str):
            completion_text = parsed.choices[0].message.content
        completion_tokens = usage.completion_tokens or estimate_tokens(completion_text)
        return CompletionResult(
            response=parsed,
            latency_seconds=time.perf_counter() - started,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            backend=self.name,
        )

    async def stream(
        self, request: ChatCompletionRequest, stats: StreamStats
    ) -> AsyncIterator[ChatCompletionChunk]:
        started = time.perf_counter()
        stats.backend = self.name
        url = f"{self.base_url}/chat/completions"
        try:
            async with self._client.stream(
                "POST",
                url,
                headers=self._headers(),
                json=self._payload(request, stream=True),
            ) as response:
                if response.status_code >= 400:
                    body = (await response.aread()).decode("utf-8", errors="replace")
                    raise ProviderError(
                        f"{self.name} returned HTTP {response.status_code}: {body[:300]}",
                        status_code=response.status_code,
                        retryable=response.status_code >= 500 or response.status_code == 429,
                        backend=self.name,
                    )

                async for line in response.aiter_lines():
                    if not line:
                        continue
                    if line.startswith(":"):
                        continue
                    if not line.startswith("data:"):
                        continue
                    data = line[5:].strip()
                    if data == "[DONE]":
                        break
                    try:
                        payload = json.loads(data)
                    except json.JSONDecodeError as exc:
                        raise ProviderError(
                            f"{self.name} sent a malformed SSE chunk",
                            status_code=502,
                            retryable=True,
                            backend=self.name,
                        ) from exc

                    chunk = ChatCompletionChunk.model_validate(payload)
                    if stats.first_token_seconds is None:
                        stats.first_token_seconds = time.perf_counter() - started
                    stats.chunks += 1
                    if chunk.choices:
                        delta = chunk.choices[0].delta.content
                        if delta:
                            stats.text += delta
                    if chunk.usage:
                        stats.prompt_tokens = chunk.usage.prompt_tokens
                        stats.completion_tokens = chunk.usage.completion_tokens
                    yield chunk
        except ProviderError:
            raise
        except httpx.TimeoutException as exc:
            raise ProviderError(
                f"{self.name} stream timed out",
                status_code=504,
                retryable=True,
                backend=self.name,
            ) from exc
        except httpx.HTTPError as exc:
            raise ProviderError(
                f"{self.name} stream transport error: {exc}",
                retryable=True,
                backend=self.name,
            ) from exc
        finally:
            stats.latency_seconds = time.perf_counter() - started
            if stats.prompt_tokens == 0:
                stats.prompt_tokens = estimate_tokens(message_text(request))
            if stats.completion_tokens == 0:
                stats.completion_tokens = estimate_tokens(stats.text)

    async def health(self) -> bool:
        try:
            response = await self._client.get(
                f"{self.base_url}/models",
                headers=self._headers(),
                timeout=httpx.Timeout(2.0, connect=1.0),
            )
        except httpx.HTTPError:
            return False
        return response.status_code < 500

    async def aclose(self) -> None:
        if self._owns_client:
            await self._client.aclose()
