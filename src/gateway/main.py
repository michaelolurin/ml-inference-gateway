"""FastAPI application: OpenAI-compatible chat gateway."""

from __future__ import annotations

import json
import logging
import time
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse
from starlette.responses import Response as StarletteResponse

from gateway import __version__
from gateway.cache import ResponseCache
from gateway.config import Settings, load_settings
from gateway.logging import configure_logging
from gateway.metrics import (
    CACHE_HITS,
    CACHE_MISSES,
    observe_fallback,
    observe_request,
    observe_tokens,
    render_metrics,
)
from gateway.models import (
    ChatCompletionRequest,
    ErrorBody,
    ErrorResponse,
    HealthResponse,
    ModelCard,
    ModelList,
    ReadyResponse,
)
from gateway.providers import StreamStats, build_provider
from gateway.providers.base import ProviderError
from gateway.ratelimit import TokenBucketLimiter
from gateway.router import (
    AllBackendsFailedError,
    ModelRouter,
    NoBackendAvailableError,
    UnknownModelError,
)

logger = logging.getLogger("gateway")

PUBLIC_PATHS = {"/healthz", "/readyz", "/metrics"}


def error_response(
    status: int,
    message: str,
    err_type: str,
    *,
    code: str | None = None,
    headers: dict[str, str] | None = None,
) -> JSONResponse:
    body = ErrorResponse(error=ErrorBody(message=message, type=err_type, code=code))
    return JSONResponse(status_code=status, content=body.model_dump(), headers=headers)


def extract_api_key(request: Request) -> str | None:
    auth = request.headers.get("authorization", "")
    if auth.lower().startswith("bearer "):
        token = auth[7:].strip()
        if token:
            return token
    header_key = request.headers.get("x-api-key")
    if header_key:
        return header_key.strip()
    return None


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or load_settings()
    configure_logging(settings.log_level)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        providers = {
            backend.name: build_provider(
                backend, connect_timeout_seconds=settings.connect_timeout_seconds
            )
            for backend in settings.backends
        }
        cache = ResponseCache(settings)
        await cache.connect()
        limiter = TokenBucketLimiter(settings)
        router = ModelRouter(settings, providers, on_fallback=observe_fallback)
        app.state.settings = settings
        app.state.providers = providers
        app.state.cache = cache
        app.state.limiter = limiter
        app.state.router = router
        logger.info("gateway started", extra={"path": "lifespan"})
        try:
            yield
        finally:
            for provider in providers.values():
                await provider.aclose()
            await cache.close()
            logger.info("gateway stopped", extra={"path": "lifespan"})

    app = FastAPI(
        title="ml-inference-gateway",
        version=__version__,
        lifespan=lifespan,
    )

    @app.middleware("http")
    async def request_context(
        request: Request,
        call_next: Callable[[Request], Awaitable[StarletteResponse]],
    ) -> StarletteResponse:
        request_id = request.headers.get("x-request-id") or uuid.uuid4().hex
        request.state.request_id = request_id
        started = time.perf_counter()
        try:
            response = await call_next(request)
        except Exception:
            duration = time.perf_counter() - started
            observe_request(request.method, request.url.path, 500, duration)
            logger.exception(
                "unhandled error",
                extra={
                    "request_id": request_id,
                    "method": request.method,
                    "path": request.url.path,
                    "status": 500,
                    "duration_ms": round(duration * 1000.0, 2),
                },
            )
            raise
        duration = time.perf_counter() - started
        response.headers["X-Request-ID"] = request_id
        observe_request(request.method, request.url.path, response.status_code, duration)
        logger.info(
            "request",
            extra={
                "request_id": request_id,
                "method": request.method,
                "path": request.url.path,
                "status": response.status_code,
                "duration_ms": round(duration * 1000.0, 2),
            },
        )
        return response

    def require_key(request: Request) -> tuple[str | None, JSONResponse | None]:
        if request.url.path in PUBLIC_PATHS:
            return None, None
        if not settings.require_api_key:
            return extract_api_key(request) or "anonymous", None
        key = extract_api_key(request)
        if not key or key not in settings.api_key_set:
            return None, error_response(
                401,
                "missing or invalid API key",
                "invalid_request_error",
                code="invalid_api_key",
            )
        return key, None

    @app.get("/healthz")
    async def healthz() -> HealthResponse:
        return HealthResponse(status="ok", version=__version__)

    @app.get("/readyz")
    async def readyz(request: Request) -> Response:
        router: ModelRouter = request.app.state.router
        cache: ResponseCache = request.app.state.cache
        backends: dict[str, str] = {}
        healthy = 0
        for name, provider in request.app.state.providers.items():
            ok = await provider.health()
            circuit = router.get_runtime(name).breaker.state.value
            backends[name] = "ok" if ok and circuit != "open" else "unavailable"
            if backends[name] == "ok":
                healthy += 1
        status = "ok" if healthy else "unavailable"
        body = ReadyResponse(status=status, backends=backends, cache=cache.backend_name)
        code = 200 if healthy else 503
        return JSONResponse(status_code=code, content=body.model_dump())

    @app.get("/metrics")
    async def metrics() -> Response:
        payload, content_type = render_metrics()
        return Response(content=payload, media_type=content_type)

    @app.get("/v1/models")
    async def list_models(request: Request) -> Response:
        _, err = require_key(request)
        if err:
            return err
        router: ModelRouter = request.app.state.router
        created = int(time.time())
        data = [
            ModelCard(id=model, created=created, owned_by="gateway")
            for model in router.known_models()
        ]
        return JSONResponse(content=ModelList(data=data).model_dump())

    @app.post("/v1/chat/completions")
    async def chat_completions(request: Request) -> Response:
        api_key, err = require_key(request)
        if err:
            return err

        limiter: TokenBucketLimiter = request.app.state.limiter
        limit = await limiter.hit(api_key or "anonymous")
        limit_headers = limit.headers()
        if not limit.allowed:
            return error_response(
                429,
                "rate limit exceeded",
                "rate_limit_error",
                code="rate_limit_exceeded",
                headers=limit_headers,
            )

        try:
            payload = await request.json()
            chat_request = ChatCompletionRequest.model_validate(payload)
        except Exception:
            return error_response(
                400,
                "invalid chat completion request",
                "invalid_request_error",
                code="invalid_body",
                headers=limit_headers,
            )

        cache: ResponseCache = request.app.state.cache
        router: ModelRouter = request.app.state.router
        headers_lc = {k.lower(): v for k, v in request.headers.items()}

        if chat_request.stream:
            return await _stream_response(chat_request, router, limit_headers)

        bypass = cache.should_bypass(chat_request, headers_lc)
        if not bypass:
            cached = await cache.get_response(chat_request)
            if cached is not None:
                CACHE_HITS.inc()
                out_headers = {**limit_headers, "X-Cache": "HIT"}
                return JSONResponse(
                    content=cached.model_dump(),
                    headers=out_headers,
                )
            CACHE_MISSES.inc()

        try:
            result = await router.complete(chat_request)
        except UnknownModelError as exc:
            return error_response(
                404,
                str(exc),
                "invalid_request_error",
                code="model_not_found",
                headers=limit_headers,
            )
        except NoBackendAvailableError as exc:
            return error_response(
                503,
                str(exc),
                "server_error",
                code="no_backend",
                headers=limit_headers,
            )
        except (AllBackendsFailedError, ProviderError) as exc:
            return error_response(
                502,
                str(exc),
                "server_error",
                code="upstream_error",
                headers=limit_headers,
            )

        if not bypass:
            await cache.set_response(chat_request, result.response)

        observe_tokens(chat_request.model, result.prompt_tokens, result.completion_tokens)
        out_headers = {
            **limit_headers,
            "X-Cache": "BYPASS" if bypass else "MISS",
            "X-Gateway-Backend": result.backend,
        }
        return JSONResponse(content=result.response.model_dump(), headers=out_headers)

    return app


async def _stream_response(
    chat_request: ChatCompletionRequest,
    router: ModelRouter,
    limit_headers: dict[str, str],
) -> Response:
    stats = StreamStats()

    async def events() -> AsyncIterator[bytes]:
        try:
            async for chunk in router.stream(chat_request, stats):
                yield f"data: {chunk.model_dump_json()}\n\n".encode()
            observe_tokens(chat_request.model, stats.prompt_tokens, stats.completion_tokens)
            yield b"data: [DONE]\n\n"
        except UnknownModelError as exc:
            err = {"error": {"message": str(exc), "type": "invalid_request_error"}}
            yield f"data: {json.dumps(err)}\n\n".encode()
        except (NoBackendAvailableError, AllBackendsFailedError, ProviderError) as exc:
            err = {"error": {"message": str(exc), "type": "server_error"}}
            yield f"data: {json.dumps(err)}\n\n".encode()

    # Validate the model exists before opening the SSE response when possible.
    try:
        router.candidates(chat_request.model)
    except UnknownModelError as exc:
        return error_response(
            404,
            str(exc),
            "invalid_request_error",
            code="model_not_found",
            headers=limit_headers,
        )

    headers = {
        **limit_headers,
        "X-Cache": "BYPASS",
        "Cache-Control": "no-cache",
        "X-Accel-Buffering": "no",
    }
    return StreamingResponse(events(), media_type="text/event-stream", headers=headers)


app = create_app()


def run() -> None:
    import uvicorn

    settings = load_settings()
    uvicorn.run(
        "gateway.main:app",
        host=settings.host,
        port=settings.port,
        log_level=settings.log_level.lower(),
    )
