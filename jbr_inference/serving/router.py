"""Routeur modele->backend (dont le streaming SSE).

Resout `model` (de la requete) -> entree de registre -> backend, dispatche, et
traduit toute defaillance en `ServingError` claire (jamais un 500 nu). Le
routeur ne connait QUE le protocole `Backend` (`jbr_inference/serving/backends/base.py`) —
jamais un backend concret (GPU/NPU/fake) : ajouter un backend reel ne change
pas une ligne de ce module.

`chat_stream` :
- Appele ssi `req.stream is True` (chemin SSE).
- IMPORTANT : `_resolve()` est appele dans `validate_chat()` AVANT la creation
  du `StreamingResponse` — ainsi les erreurs 404/503 (model non trouve,
  backend indisponible) se produisent dans le scope de la requete HTTP, avant
  que le status code 200 ne soit emis. Seules les erreurs mid-stream (apres
  le premier yield) sont gerees en-flux via des events SSE d'erreur JSON.
- Retourne un `Iterator[str]` de lignes SSE completes (`data: {...}\\n\\n` +
  `data: [DONE]\\n\\n`), utilise par `StreamingResponse` dans `app.py`.
- Erreur mid-stream -> event SSE d'erreur JSON (`data: {"error": ...}`) puis
  terminaison propre du flux : jamais un flux tronque silencieux, jamais un
  500 nu apres le debut du flux.
- `stream:false`/absent -> `chat()` bloquant **strictement inchange** (V1).
"""

import json
import time
import uuid
from collections.abc import Iterator

from jbr_inference.models.registry import ModelEntry, ModelRegistry
from jbr_inference.serving.backends.base import Backend, BackendUnavailableError
from jbr_inference.serving.errors import backend_unavailable, model_not_found, task_not_supported
from jbr_inference.serving.schemas import (
    AnonymizeEntity,
    AnonymizeRequest,
    AnonymizeResponse,
    ChatCompletionChoice,
    ChatCompletionChunk,
    ChatCompletionChunkChoice,
    ChatCompletionChunkDelta,
    ChatCompletionRequest,
    ChatCompletionResponse,
    ChatMessage,
    ModelInfo,
    ModelsListResponse,
    Usage,
)


class Router:
    """Resout, dispatche et traduit les erreurs — le seul point qui connait
    a la fois le registre et les backends cables."""

    def __init__(self, *, registry: ModelRegistry, backends: dict[str, Backend]) -> None:
        self._registry = registry
        self._backends = backends

    def list_models(self) -> ModelsListResponse:
        """`GET /v1/models` — tous les modeles valides du registre.

        Le champ `status` (ecart OpenAI) est calcule pour chaque entree
        via le protocole `Backend` neutre (health + available_models) — le router
        n'importe jamais un backend concret (zero couplage preserve). Un modele est
        `loaded` ssi son backend est cable, `health()==True`, et `model_id` figure
        dans `backend.available_models()`.
        """
        items: list[ModelInfo] = []
        for entry in self._registry.list():
            backend = self._backends.get(entry.backend)
            status = "unloaded"
            if backend is not None:
                try:
                    if backend.health() and entry.model_id in backend.available_models():
                        status = "loaded"
                except Exception:
                    # health()/available_models() ne doit jamais faire remonter une exception
                    # visible ici — on reste en unloaded si le backend explose.
                    status = "unloaded"
            items.append(ModelInfo(id=entry.model_id, owned_by=entry.backend, status=status))
        return ModelsListResponse(data=items)

    def chat(self, req: ChatCompletionRequest) -> ChatCompletionResponse:
        """`POST /v1/chat/completions` — route vers le backend du modele demande.

        Voie bloquante (V1) : appelee ssi `req.stream` est None ou False.
        Contrat **strictement inchange** — retro-compat garantie.
        """
        entry, backend = self._resolve(req.model, task="chat")
        messages = [m.model_dump() for m in req.messages]
        try:
            message = backend.generate(model=entry.model_id, messages=messages)
        except BackendUnavailableError as exc:
            raise backend_unavailable(entry.backend) from exc
        return ChatCompletionResponse(
            id=f"chatcmpl-{uuid.uuid4().hex[:24]}",
            created=int(time.time()),
            model=entry.model_id,
            choices=[
                ChatCompletionChoice(
                    index=0,
                    message=ChatMessage(role=message["role"], content=message["content"]),
                    finish_reason="stop",
                )
            ],
            # Comptage de tokens reel hors perimetre du fake/contrat — les
            # backends reels (GPU/NPU) rempliront ces champs.
            usage=Usage(prompt_tokens=0, completion_tokens=0, total_tokens=0),
        )

    def validate_chat_stream(self, req: ChatCompletionRequest) -> tuple[ModelEntry, Backend]:
        """Valide et resout le modele/backend pour le streaming AVANT de creer le generateur.

        A appeler depuis le handler de route (app.py) AVANT de creer le
        `StreamingResponse` — ainsi les erreurs 404/503 (modele non trouve,
        backend indisponible) se produisent dans le scope HTTP et retournent
        un vrai status code d'erreur (pas 200 avec un event SSE d'erreur).

        Retourne `(entry, backend)` a passer a `chat_stream_from_resolved()`.
        """
        return self._resolve(req.model, task="chat")

    def chat_stream_from_resolved(
        self,
        req: ChatCompletionRequest,
        entry: ModelEntry,
        backend: Backend,
    ) -> Iterator[str]:
        """`POST /v1/chat/completions` avec `stream:true` — flux SSE.

        Appele apres `validate_chat_stream()` — `entry` et `backend` sont deja
        valides. Le `_resolve()` n'est PAS rappele ici car le generateur Python
        ne s'execute que lors de l'iteration par `StreamingResponse` (apres
        que le status 200 est parti) — rappeler `_resolve()` ici produirait
        un 200 + event d'erreur au lieu d'un 503 propre.

        Yield des lignes SSE completes (`data: {...}\\n\\n` puis `data: [DONE]\\n\\n`).
        Utilise par `StreamingResponse(media_type="text/event-stream")` dans app.py.

        Forme de chaque event :
          data: <JSON chat.completion.chunk>\\n\\n
        Terminaison :
          data: [DONE]\\n\\n

        Erreur mid-stream (BackendUnavailableError apres le debut du flux) :
          data: {"error": {"message": ..., "type": "service_unavailable_error",
                            "code": "backend_unavailable"}}\\n\\n
          (puis arret du generateur — pas de [DONE] apres une erreur)

        Un backend qui ne supporte pas generate_stream (NotImplementedError) est
        traite comme une indisponibilite (503-equivalent dans le flux).
        """
        messages = [m.model_dump() for m in req.messages]
        completion_id = f"chatcmpl-{uuid.uuid4().hex[:24]}"
        created = int(time.time())

        def _make_chunk(delta: ChatCompletionChunkDelta, finish_reason: str | None = None) -> str:
            chunk = ChatCompletionChunk(
                id=completion_id,
                created=created,
                model=entry.model_id,
                choices=[
                    ChatCompletionChunkChoice(
                        index=0,
                        delta=delta,
                        finish_reason=finish_reason,
                    )
                ],
            )
            return f"data: {chunk.model_dump_json()}\n\n"

        # Chunk d'ouverture : role=assistant, content="" (forme OpenAI).
        yield _make_chunk(ChatCompletionChunkDelta(role="assistant", content=""))

        try:
            gen = backend.generate_stream(model=entry.model_id, messages=messages)
        except NotImplementedError:
            # Backend sans support streaming : event d'erreur + arret.
            yield (
                f'data: {{"error": {{"message": "Backend {entry.backend!r} does not support '
                f'streaming.", "type": "service_unavailable_error", '
                f'"code": "backend_unavailable"}}}}\n\n'
            )
            return
        except BackendUnavailableError as exc:
            yield (
                f'data: {{"error": {{"message": {json.dumps(str(exc))}, '
                f'"type": "service_unavailable_error", '
                f'"code": "backend_unavailable"}}}}\n\n'
            )
            return

        # Relay des chunks de contenu.
        try:
            for content_chunk in gen:
                yield _make_chunk(ChatCompletionChunkDelta(content=content_chunk))
        except BackendUnavailableError as exc:
            # Panne reseau mid-stream : event d'erreur JSON, pas de [DONE].
            yield (
                f'data: {{"error": {{"message": {json.dumps(str(exc))}, '
                f'"type": "service_unavailable_error", '
                f'"code": "backend_unavailable"}}}}\n\n'
            )
            return

        # Chunk final : finish_reason="stop", delta vide.
        yield _make_chunk(ChatCompletionChunkDelta(content=""), finish_reason="stop")
        yield "data: [DONE]\n\n"

    def anonymize(self, req: AnonymizeRequest) -> AnonymizeResponse:
        """`POST /v1/anonymize` — route vers le backend du modele demande."""
        entry, backend = self._resolve(req.model, task="anonymize")
        try:
            result = backend.run(model=entry.model_id, task="anonymize", payload={"text": req.text})
        except BackendUnavailableError as exc:
            raise backend_unavailable(entry.backend) from exc
        return AnonymizeResponse(
            model=entry.model_id,
            entities=[AnonymizeEntity(**entity) for entity in result["entities"]],
            anonymized_text=result["anonymized_text"],
        )

    def _resolve(self, model_id: str, *, task: str) -> tuple[ModelEntry, Backend]:
        entry = self._registry.get(model_id)
        if entry is None:
            raise model_not_found(model_id)
        if entry.task != task:
            raise task_not_supported(model_id, task, entry.task)
        backend = self._backends.get(entry.backend)
        if backend is None or not backend.health():
            raise backend_unavailable(entry.backend)
        return entry, backend
