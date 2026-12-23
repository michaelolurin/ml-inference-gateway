"""Async provider contract shared by HTTP backends and the local mock."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import AsyncIterator
from dataclasses import dataclass, field

from gateway.models import ChatCompletionChunk, ChatCompletionRequest, ChatCompletionResponse


class ProviderError(Exception):
    """Raised when an upstream call fails or returns an unusable payload."""

    def __init__(
        self,
        message: str,
        *,
        status_code: int | None = None,
        retryable: bool = True,
        backend: str | None = None,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.retryable = retryable
        self.backend = backend


@dataclass
class CompletionResult:
    response: ChatCompletionResponse
    latency_seconds: float
    prompt_tokens: int
    completion_tokens: int
    backend: str


@dataclass
class StreamStats:
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency_seconds: float = 0.0
    first_token_seconds: float | None = None
    backend: str = ""
    chunks: int = 0
    text: str = field(default="")


class Provider(ABC):
    """One backend that can serve chat completions."""

    name: str

    @abstractmethod
    async def complete(self, request: ChatCompletionRequest) -> CompletionResult:
        """Return a full JSON completion plus latency and token usage."""

    @abstractmethod
    def stream(
        self, request: ChatCompletionRequest, stats: StreamStats
    ) -> AsyncIterator[ChatCompletionChunk]:
        """Yield SSE-decoded chunks. Fill `stats` as the stream progresses."""

    @abstractmethod
    async def health(self) -> bool:
        """Return True if the backend looks reachable."""

    async def aclose(self) -> None:
        return None
