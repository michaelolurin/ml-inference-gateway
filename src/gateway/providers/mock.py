"""Deterministic in-process provider for offline development and tests."""

from __future__ import annotations

import asyncio
import hashlib
import time
from collections.abc import AsyncIterator

from gateway.models import (
    ChatCompletionChoice,
    ChatCompletionChunk,
    ChatCompletionChunkChoice,
    ChatCompletionChunkDelta,
    ChatCompletionRequest,
    ChatCompletionResponse,
    ChatMessage,
    Usage,
)
from gateway.providers.base import CompletionResult, Provider, ProviderError, StreamStats


def estimate_tokens(text: str) -> int:
    if not text:
        return 0
    # Cheap stand-in for a tokenizer. Fine for mock accounting and tests.
    return max(1, (len(text) + 3) // 4)


def message_text(request: ChatCompletionRequest) -> str:
    parts: list[str] = []
    for message in request.messages:
        content = message.content
        if isinstance(content, str):
            parts.append(content)
        elif isinstance(content, list):
            for item in content:
                if isinstance(item, dict) and item.get("type") == "text":
                    parts.append(str(item.get("text", "")))
    return "\n".join(parts)


class MockProvider(Provider):
    def __init__(
        self,
        name: str,
        *,
        fail: bool = False,
        latency_ms: float = 0.0,
        owned_by: str = "mock",
    ) -> None:
        self.name = name
        self.fail = fail
        self.latency_ms = latency_ms
        self.owned_by = owned_by
        self.calls = 0
        self.stream_calls = 0

    def set_fail(self, fail: bool) -> None:
        self.fail = fail

    async def complete(self, request: ChatCompletionRequest) -> CompletionResult:
        self.calls += 1
        started = time.perf_counter()
        await self._maybe_delay()
        self._raise_if_failing()

        prompt = message_text(request)
        digest = hashlib.sha256(f"{request.model}:{prompt}".encode()).hexdigest()[:12]
        content = f"mock:{self.name}:{request.model}:{digest}"
        prompt_tokens = estimate_tokens(prompt)
        completion_tokens = estimate_tokens(content)
        created = int(time.time())
        response = ChatCompletionResponse(
            id=f"chatcmpl-mock-{digest}",
            created=created,
            model=request.model,
            choices=[
                ChatCompletionChoice(
                    index=0,
                    message=ChatMessage(role="assistant", content=content),
                    finish_reason="stop",
                )
            ],
            usage=Usage(
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                total_tokens=prompt_tokens + completion_tokens,
            ),
            system_fingerprint=f"mock-{self.name}",
        )
        latency = time.perf_counter() - started
        return CompletionResult(
            response=response,
            latency_seconds=latency,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            backend=self.name,
        )

    async def stream(
        self, request: ChatCompletionRequest, stats: StreamStats
    ) -> AsyncIterator[ChatCompletionChunk]:
        self.stream_calls += 1
        started = time.perf_counter()
        stats.backend = self.name
        await self._maybe_delay()
        self._raise_if_failing()

        prompt = message_text(request)
        digest = hashlib.sha256(f"{request.model}:{prompt}".encode()).hexdigest()[:12]
        content = f"mock:{self.name}:{request.model}:{digest}"
        completion_id = f"chatcmpl-mock-{digest}"
        created = int(time.time())

        yield ChatCompletionChunk(
            id=completion_id,
            created=created,
            model=request.model,
            choices=[
                ChatCompletionChunkChoice(
                    index=0,
                    delta=ChatCompletionChunkDelta(role="assistant", content=""),
                )
            ],
        )

        # Split on colon groups so clients see more than one content chunk.
        pieces = [content[i : i + 8] for i in range(0, len(content), 8)] or [content]
        for piece in pieces:
            if stats.first_token_seconds is None:
                stats.first_token_seconds = time.perf_counter() - started
            stats.text += piece
            stats.chunks += 1
            yield ChatCompletionChunk(
                id=completion_id,
                created=created,
                model=request.model,
                choices=[
                    ChatCompletionChunkChoice(
                        index=0,
                        delta=ChatCompletionChunkDelta(content=piece),
                    )
                ],
            )

        stats.prompt_tokens = estimate_tokens(prompt)
        stats.completion_tokens = estimate_tokens(content)
        stats.latency_seconds = time.perf_counter() - started
        yield ChatCompletionChunk(
            id=completion_id,
            created=created,
            model=request.model,
            choices=[
                ChatCompletionChunkChoice(
                    index=0,
                    delta=ChatCompletionChunkDelta(),
                    finish_reason="stop",
                )
            ],
            usage=Usage(
                prompt_tokens=stats.prompt_tokens,
                completion_tokens=stats.completion_tokens,
                total_tokens=stats.prompt_tokens + stats.completion_tokens,
            ),
        )

    async def health(self) -> bool:
        return not self.fail

    async def _maybe_delay(self) -> None:
        if self.latency_ms > 0:
            await asyncio.sleep(self.latency_ms / 1000.0)

    def _raise_if_failing(self) -> None:
        if self.fail:
            raise ProviderError(
                f"mock backend {self.name} is configured to fail",
                status_code=503,
                retryable=True,
                backend=self.name,
            )
