"""ASGI app — wires the router onto the OpenAI-compatible API.

`create_app()` is a factory: tests inject a test registry/test backends
(e.g. `FakeBackend(available=False)` to exercise degradation) without
depending on the default registry or on a network process. `app` (module-level)
is the real instance, served by `uvicorn jbr_inference.serving.app:app` locally/in CI.

Management surface:
- CORS restricted to any loopback origin whatever the port
  (`allow_origin_regex`), never `*` nor a fixed list of ports.
- Admin router mounted ONLY if `JBR_INFERENCE_ENABLE_ADMIN=1` (closed
  vocabulary — only the exact value `"1"` enables it; WARN and discard otherwise).
- Fail-closed Origin guard on every /admin/* route.
- Documented loopback bind: the service must listen on `127.0.0.1` (never
  `0.0.0.0` in V1).

SSE streaming:
- `POST /v1/chat/completions` with `stream:true` => `StreamingResponse`
  (`text/event-stream`), OpenAI `chat.completion.chunk` chunks, terminated by
  `data: [DONE]`.
- `stream:false`/absent => V1 blocking path, **strictly unchanged**.
- The CORS guard and the catch-all exception_handler remain valid for the stream.
  Note: FastAPI exception_handlers do NOT catch exceptions raised
  from a `StreamingResponse` generator (the stream has already started) —
  mid-stream errors are handled in-stream in `router.chat_stream()`.
"""

from __future__ import annotations

import logging
import os

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, Response, StreamingResponse

from jbr_inference.backends.gpu.adapter import LlamaCppGpuBackend
from jbr_inference.backends.npu.adapter import OpenVinoNpuBackend
from jbr_inference.models.registry import ModelRegistry
from jbr_inference.serving.backends.base import Backend
from jbr_inference.serving.backends.fake import FakeBackend
from jbr_inference.serving.errors import ServingError
from jbr_inference.serving.origin_guard import is_loopback_origin
from jbr_inference.serving.router import Router
from jbr_inference.serving.schemas import (
    AnonymizeRequest,
    AnonymizeResponse,
    ChatCompletionRequest,
    ModelsListResponse,
)

logger = logging.getLogger(__name__)

# Exact value that enables the admin router (closed vocabulary).
# Any other value (unset, empty, "0", "true", …) => admin not mounted + WARN.
_ADMIN_ENABLE_VALUE = "1"


def _resolve_enable_admin(env_value: str | None) -> bool:
    """Resolve the value of `JBR_INFERENCE_ENABLE_ADMIN` (closed vocabulary).

    Only the exact value `"1"` enables the admin router. Any other value
    (unset, empty, "0", other) => False, with a WARN if the value is non-empty and != "1"
    (WARN and discard, never a silent cast).
    """
    if env_value is None or env_value == "":
        return False
    if env_value == _ADMIN_ENABLE_VALUE:
        return True
    # Value present but outside the closed vocabulary: WARN and discard (never a silent cast).
    logger.warning(
        'JBR_INFERENCE_ENABLE_ADMIN=%r is outside the closed vocabulary (only "1" enables admin) '
        "— admin router NOT mounted.",
        env_value,
    )
    return False


def create_app(
    *,
    registry: ModelRegistry | None = None,
    backends: dict[str, Backend] | None = None,
    enable_admin: bool | None = None,
) -> FastAPI:
    """Build the ASGI app.

    By default: the `jbr_inference/models/registry.toml` registry + the `fake` backend + the
    `gpu` backend (`LlamaCppGpuBackend`) + the `npu` backend (`OpenVinoNpuBackend`), both
    HTTP proxies that never import `llama_cpp`/`openvino`: wiring
    them here does NOT couple the base venv to CUDA/OpenVINO (see
    `jbr_inference/backends/gpu/adapter.py`, `jbr_inference/backends/npu/adapter.py`).
    As long as no real GPU/NPU server is running (see
    `jbr_inference/backends/gpu/README.md`,
    `jbr_inference/backends/npu/README.md`), `health()` returns `False` and the matching
    registry models answer 503 `backend_unavailable` —
    expected behaviour in CI/offline (see `router.py`), never an import
    error, never a venv coupling.

    `enable_admin`: if None, resolved from `JBR_INFERENCE_ENABLE_ADMIN` (closed
    vocabulary, only "1" enables). Passing True/False directly lets tests
    inject the value without going through the environment.
    """
    resolved_registry = registry if registry is not None else ModelRegistry.load()
    resolved_backends: dict[str, Backend] = (
        backends
        if backends is not None
        else {"fake": FakeBackend(), "gpu": LlamaCppGpuBackend(), "npu": OpenVinoNpuBackend()}
    )
    router = Router(registry=resolved_registry, backends=resolved_backends)

    # Admin opt-in resolution (closed vocabulary).
    if enable_admin is None:
        enable_admin = _resolve_enable_admin(os.environ.get("JBR_INFERENCE_ENABLE_ADMIN"))

    fastapi_app = FastAPI(title="jbr-inference serving", version="0.1.3")
    fastapi_app.state.router = router

    # --- CORS loopback ---
    # Accepts any loopback origin whatever the port — never `*` nor a fixed list.
    # A local web client can run on any port (3000, 5173, etc.).
    # Consistent with the Origin guard below (same origins accepted).
    # Note: the CORS headers (Access-Control-Allow-Origin, etc.) are also
    # emitted on StreamingResponse responses — Starlette's CORSMiddleware
    # adds them before the body starts to stream.
    fastapi_app.add_middleware(
        CORSMiddleware,
        allow_origin_regex=r"^https?://(localhost|127\.0\.0\.1)(:\d+)?$",
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # --- Fail-closed Origin guard for /admin/* ---
    # Pure-Python middleware applied BEFORE any I/O on the admin routes.
    # Request without Origin or with a non-loopback Origin → 403 (never a bare 500).
    @fastapi_app.middleware("http")
    async def _origin_guard(request: Request, call_next):  # type: ignore[no-untyped-def]
        if request.url.path.startswith("/admin/"):
            origin = request.headers.get("origin")
            if not is_loopback_origin(origin):
                return JSONResponse(
                    status_code=403,
                    content={
                        "error": {
                            "message": (
                                "Access denied: the Origin header is missing or "
                                "non-loopback (fail-closed)."
                            ),
                            "type": "forbidden",
                            "code": "origin_not_allowed",
                        }
                    },
                )
        return await call_next(request)

    @fastapi_app.exception_handler(ServingError)
    async def _serving_error_handler(_: Request, exc: ServingError) -> JSONResponse:
        return JSONResponse(status_code=exc.status_code, content=exc.to_body())

    @fastapi_app.exception_handler(Exception)
    async def _unhandled_exception_handler(_: Request, exc: Exception) -> JSONResponse:
        """Defence in depth.

        `ServingError` covers anticipated failures (404/400/503), but a real
        backend can raise an unanticipated raw exception
        (e.g. `httpx.ConnectError`, network timeout...) that never goes through
        `jbr_inference/serving/errors.py`. Without this handler, Starlette returns a
        "bare" 500 (outside the contract's `{"error": {...}}` envelope). This catch-all
        guarantees that NO exception leaves the app without the envelope — the
        generic `internal_error` code explicitly signals a case that is not
        specifically mapped (in the absence of a more precise `ServingError`
        raised at the point of origin).

        Note: mid-stream errors (after `StreamingResponse` has
        started emitting) do NOT go through this handler (the HTTP stream has already
        started, the 200 headers are gone). These errors are handled in-stream
        by `router.chat_stream()` (JSON error SSE event + clean stop).
        """
        return JSONResponse(
            status_code=500,
            content={
                "error": {
                    "message": f"Unexpected error: {exc}",
                    "type": "internal_error",
                    "code": "internal_error",
                }
            },
        )

    @fastapi_app.get("/v1/models", response_model=ModelsListResponse)
    def list_models() -> ModelsListResponse:
        return router.list_models()

    @fastapi_app.post("/v1/chat/completions", response_model=None)
    def chat_completions(req: ChatCompletionRequest) -> Response:
        """Stream/non-stream fork.

        `stream:true` -> `StreamingResponse(text/event-stream)` of SSE chunks.
        `stream:false`/absent -> V1 blocking response (unchanged).

        `response_model=None`: FastAPI cannot validate the return type
        of a `StreamingResponse` via Pydantic. The contract is exercised by the
        tests (`test_streaming.py`, `test_api.py`).

        IMPORTANT — order of operations for the stream:true path:
        1. `validate_chat_stream()` is called HERE, within the route handler's
           scope (before the 200 status is emitted). Any `ServingError`
           raised (model_not_found 404, backend_unavailable 503) is handled by the
           FastAPI exception handler and returns the right HTTP code.
        2. Only if validation succeeds, `StreamingResponse` is created with
           `chat_stream_from_resolved()` — mid-stream errors (after the
           first yield) are then handled in-stream (JSON error SSE event).
        """
        if req.stream:
            # Eager validation: raises ServingError before the stream begins.
            entry, backend = router.validate_chat_stream(req)
            return StreamingResponse(
                router.chat_stream_from_resolved(req, entry, backend),
                media_type="text/event-stream",
                headers={
                    # Disables caching on the client/proxy side.
                    "Cache-Control": "no-cache",
                    # Signals the SSE content type to any intermediate proxy.
                    "X-Accel-Buffering": "no",
                },
            )
        return router.chat(req)

    @fastapi_app.post("/v1/anonymize", response_model=AnonymizeResponse)
    def anonymize(req: AnonymizeRequest) -> AnonymizeResponse:
        return router.anonymize(req)

    # --- Admin router (opt-in, default OFF) ---
    if enable_admin:
        from jbr_inference.backends.gpu.config import GpuBackendConfig
        from jbr_inference.backends.gpu.lifecycle import GpuLifecycleManager
        from jbr_inference.serving.admin import build_admin_router

        gpu_config = GpuBackendConfig.from_env()
        manager = GpuLifecycleManager(config=gpu_config, registry=resolved_registry)
        fastapi_app.state.manager = manager
        admin_router = build_admin_router(manager)
        fastapi_app.include_router(admin_router, prefix="/admin")
        logger.info(
            "jbr_inference.serving.app: admin router mounted (JBR_INFERENCE_ENABLE_ADMIN=1)"
        )
    else:
        fastapi_app.state.manager = None
        logger.info(
            "jbr_inference.serving.app: admin router not mounted (JBR_INFERENCE_ENABLE_ADMIN≠1)"
        )

    return fastapi_app


app = create_app()
