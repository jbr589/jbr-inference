"""App ASGI — câble le routeur sur l'API OpenAI-compatible.

`create_app()` est une factory : les tests injectent un registre/des backends
de test (ex. `FakeBackend(available=False)` pour exercer la dégradation) sans
dépendre du registre par défaut ni d'un process réseau. `app` (module-level)
est l'instance réelle, servie par `uvicorn jbr_inference.serving.app:app` en local/CI.

Surface de management :
- CORS restreint à toute origine loopback quel que soit le port
  (`allow_origin_regex`), jamais `*` ni liste de ports figée.
- Router admin monté UNIQUEMENT si `JBR_INFERENCE_ENABLE_ADMIN=1` (vocabulaire
  fermé — seule la valeur exacte `"1"` active ; WARN+écarte sinon).
- Garde Origin fail-closed sur toutes les routes /admin/*.
- Bind loopback documenté : le serving doit écouter `127.0.0.1` (jamais
  `0.0.0.0` en V1).

Streaming SSE :
- `POST /v1/chat/completions` avec `stream:true` ⇒ `StreamingResponse`
  (`text/event-stream`), chunks OpenAI `chat.completion.chunk`, terminé par
  `data: [DONE]`.
- `stream:false`/absent ⇒ voie bloquante V1 **strictement inchangée**.
- La garde CORS et l'exception_handler catch-all restent valables pour le flux.
  Note : les exception_handlers FastAPI ne catchent PAS les exceptions levées
  depuis un générateur `StreamingResponse` (le flux a déjà commencé) — les
  erreurs mid-stream sont traitées en-flux dans `router.chat_stream()`.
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

# Valeur exacte qui active le router admin (vocabulaire fermé).
# Toute autre valeur (absent, vide, "0", "true", …) ⇒ admin non monté + WARN.
_ADMIN_ENABLE_VALUE = "1"


def _resolve_enable_admin(env_value: str | None) -> bool:
    """Résout la valeur de `JBR_INFERENCE_ENABLE_ADMIN` (vocabulaire fermé).

    Seule la valeur exacte `"1"` active le router admin. Toute autre valeur
    (absent, vide, "0", autre) ⇒ False + WARN si valeur non vide et ≠ "1"
    (WARN+écarte, jamais de cast silencieux).
    """
    if env_value is None or env_value == "":
        return False
    if env_value == _ADMIN_ENABLE_VALUE:
        return True
    # Valeur présente mais hors vocab fermé : WARN + écarte (jamais cast silencieux).
    logger.warning(
        'JBR_INFERENCE_ENABLE_ADMIN=%r est hors vocab fermé (seule "1" active l\'admin) '
        "— router admin NON monté.",
        env_value,
    )
    return False


def create_app(
    *,
    registry: ModelRegistry | None = None,
    backends: dict[str, Backend] | None = None,
    enable_admin: bool | None = None,
) -> FastAPI:
    """Construit l'app ASGI.

    Par défaut : registre `jbr_inference/models/registry.toml` + backend `fake` + backend
    `gpu` (`LlamaCppGpuBackend`) + backend `npu` (`OpenVinoNpuBackend`), les
    deux en proxy HTTP qui n'importent jamais `llama_cpp`/`openvino` : les
    câbler ici ne couple PAS le venv de base à CUDA/OpenVINO (cf.
    `jbr_inference/backends/gpu/adapter.py`, `jbr_inference/backends/npu/adapter.py`).
    Tant qu'un serveur GPU/NPU réel n'est pas lancé (cf.
    `jbr_inference/backends/gpu/README.md`,
    `jbr_inference/backends/npu/README.md`), `health()` renvoie `False` et les modèles
    correspondants du registre répondent 503 `backend_unavailable` —
    comportement attendu en CI/hors-ligne (cf. `router.py`), jamais une erreur
    d'import, jamais un couplage venv.

    `enable_admin` : si None, résolu depuis `JBR_INFERENCE_ENABLE_ADMIN` (vocab
    fermé, seule "1" active). Passer True/False directement permet aux tests
    d'injecter la valeur sans passer par l'environnement.
    """
    resolved_registry = registry if registry is not None else ModelRegistry.load()
    resolved_backends: dict[str, Backend] = (
        backends
        if backends is not None
        else {"fake": FakeBackend(), "gpu": LlamaCppGpuBackend(), "npu": OpenVinoNpuBackend()}
    )
    router = Router(registry=resolved_registry, backends=resolved_backends)

    # Résolution opt-in admin (vocabulaire fermé).
    if enable_admin is None:
        enable_admin = _resolve_enable_admin(os.environ.get("JBR_INFERENCE_ENABLE_ADMIN"))

    fastapi_app = FastAPI(title="jbr-inference serving", version="0.1.0")
    fastapi_app.state.router = router

    # --- CORS loopback ---
    # Accepte toute origine loopback quel que soit le port — jamais `*` ni liste figée.
    # Un client web local peut tourner sur n'importe quel port (3000, 5173, etc.).
    # Cohérent avec la garde Origin ci-dessous (mêmes origines acceptées).
    # Note : les headers CORS (Access-Control-Allow-Origin, etc.) sont aussi
    # émis sur les réponses StreamingResponse — le middleware CORSMiddleware de
    # Starlette les ajoute avant que le corps ne commence à streamer.
    fastapi_app.add_middleware(
        CORSMiddleware,
        allow_origin_regex=r"^https?://(localhost|127\.0\.0\.1)(:\d+)?$",
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # --- Garde Origin fail-closed pour /admin/* ---
    # Middleware pur Python appliqué AVANT toute I/O sur les routes admin.
    # Requête sans Origin ou avec Origin non-loopback → 403 (jamais 500 nu).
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
                                "Accès refusé : l'en-tête Origin est absent ou "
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
        """Défense en profondeur.

        `ServingError` couvre les échecs anticipés (404/400/503), mais un
        backend réel peut lever une exception brute non anticipée
        (ex. `httpx.ConnectError`, timeout réseau...) qui ne passe jamais par
        `jbr_inference/serving/errors.py`. Sans ce handler, Starlette renvoie un
        500 "nu" (hors de l'enveloppe `{"error": {...}}` du contrat). Ce catch-all
        garantit qu'AUCUNE exception ne quitte l'app sans l'enveloppe — le
        code générique `internal_error` signale explicitement qu'il s'agit
        d'un cas non spécifiquement mappé (à défaut d'un `ServingError` plus
        précis levé par le point d'origine).

        Note : les erreurs mid-stream (après que `StreamingResponse` a
        commencé d'émettre) NE passent PAS par ce handler (le flux HTTP a déjà
        démarré, les headers 200 sont partis). Ces erreurs sont gérées en-flux
        par `router.chat_stream()` (event SSE d'erreur JSON + arrêt propre).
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
        """Bifurcation stream/non-stream.

        `stream:true` -> `StreamingResponse(text/event-stream)` de chunks SSE.
        `stream:false`/absent -> reponse bloquante V1 (inchangee).

        `response_model=None` : FastAPI ne peut pas valider le type de retour
        d'une `StreamingResponse` via Pydantic. Le contrat est exerce par les
        tests (`test_streaming.py`, `test_api.py`).

        IMPORTANT — ordre des operations pour le chemin stream:true :
        1. `validate_chat_stream()` est appele ICI, dans le scope du handler
           de route (avant que le status 200 ne soit emis). Toute `ServingError`
           levee (model_not_found 404, backend_unavailable 503) est traitee par
           le handler d'exception FastAPI et retourne le bon code HTTP.
        2. Seulement si la validation reussit, `StreamingResponse` est cree avec
           `chat_stream_from_resolved()` — les erreurs mid-stream (apres le
           premier yield) sont alors gerees en-flux (event SSE d'erreur JSON).
        """
        if req.stream:
            # Validation eagre : leve ServingError avant le debut du flux.
            entry, backend = router.validate_chat_stream(req)
            return StreamingResponse(
                router.chat_stream_from_resolved(req, entry, backend),
                media_type="text/event-stream",
                headers={
                    # Desactive la mise en cache cote client/proxy.
                    "Cache-Control": "no-cache",
                    # Signale le type de contenu SSE a tout proxy intermediaire.
                    "X-Accel-Buffering": "no",
                },
            )
        return router.chat(req)

    @fastapi_app.post("/v1/anonymize", response_model=AnonymizeResponse)
    def anonymize(req: AnonymizeRequest) -> AnonymizeResponse:
        return router.anonymize(req)

    # --- Router admin (opt-in défaut OFF) ---
    if enable_admin:
        from jbr_inference.backends.gpu.config import GpuBackendConfig
        from jbr_inference.backends.gpu.lifecycle import GpuLifecycleManager
        from jbr_inference.serving.admin import build_admin_router

        gpu_config = GpuBackendConfig.from_env()
        manager = GpuLifecycleManager(config=gpu_config, registry=resolved_registry)
        fastapi_app.state.manager = manager
        admin_router = build_admin_router(manager)
        fastapi_app.include_router(admin_router, prefix="/admin")
        logger.info("jbr_inference.serving.app: router admin monté (JBR_INFERENCE_ENABLE_ADMIN=1)")
    else:
        fastapi_app.state.manager = None
        logger.info(
            "jbr_inference.serving.app: router admin non monté (JBR_INFERENCE_ENABLE_ADMIN≠1)"
        )

    return fastapi_app


app = create_app()
