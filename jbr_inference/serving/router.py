"""Model->backend router (including SSE streaming).

Resolves `model` (from the request) -> registry entry -> backend, dispatches, and
translates any failure into a clear `ServingError` (never a bare 500). The
router knows ONLY the `Backend` protocol (`jbr_inference/serving/backends/base.py`) —
never a concrete backend (GPU/NPU/fake): adding a real backend does not change
a line of this module.

`chat_stream`:
- Called iff `req.stream is True` (SSE path).
- IMPORTANT: `_resolve()` is called in `validate_chat()` BEFORE the
  `StreamingResponse` is created — so the 404/503 errors (model not found,
  backend unavailable) occur within the scope of the HTTP request, before
  the 200 status code is emitted. Only mid-stream errors (after
  the first yield) are handled in-stream via JSON error SSE events.
- Returns an `Iterator[str]` of complete SSE lines (`data: {...}\\n\\n` +
  `data: [DONE]\\n\\n`), used by `StreamingResponse` in `app.py`.
- Mid-stream error -> JSON error SSE event (`data: {"error": ...}`) then
  clean termination of the stream: never a silently truncated stream, never a
  bare 500 after the stream has started.
- `stream:false`/absent -> blocking `chat()`, **strictly unchanged** (V1).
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
    """Resolves, dispatches and translates errors — the only point that knows
    both the registry and the wired backends."""

    def __init__(self, *, registry: ModelRegistry, backends: dict[str, Backend]) -> None:
        self._registry = registry
        self._backends = backends

    def list_models(self) -> ModelsListResponse:
        """`GET /v1/models` — all the valid models of the registry.

        The `status` field (OpenAI deviation) is computed for each entry
        via the neutral `Backend` protocol (health + available_models) — the router
        never imports a concrete backend (zero coupling preserved). A model is
        `loaded` iff its backend is wired, `health()==True`, and `model_id` appears
        in `backend.available_models()`.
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
                    # health()/available_models() must never let a visible exception
                    # surface here — we stay unloaded if the backend blows up.
                    status = "unloaded"
            items.append(ModelInfo(id=entry.model_id, owned_by=entry.backend, status=status))
        return ModelsListResponse(data=items)

    def chat(self, req: ChatCompletionRequest) -> ChatCompletionResponse:
        """`POST /v1/chat/completions` — routes to the backend of the requested model.

        Blocking path (V1): called iff `req.stream` is None or False.
        Contract **strictly unchanged** — backward compatibility guaranteed.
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
            # Real token counting is out of scope for the fake/contract — the
            # real backends (GPU/NPU) will fill these fields.
            usage=Usage(prompt_tokens=0, completion_tokens=0, total_tokens=0),
        )

    def validate_chat_stream(self, req: ChatCompletionRequest) -> tuple[ModelEntry, Backend]:
        """Validate and resolve the model/backend for streaming BEFORE creating the generator.

        To be called from the route handler (app.py) BEFORE creating the
        `StreamingResponse` — so the 404/503 errors (model not found,
        backend unavailable) occur within the HTTP scope and return
        a real error status code (not 200 with an error SSE event).

        Returns `(entry, backend)` to pass to `chat_stream_from_resolved()`.
        """
        return self._resolve(req.model, task="chat")

    def chat_stream_from_resolved(
        self,
        req: ChatCompletionRequest,
        entry: ModelEntry,
        backend: Backend,
    ) -> Iterator[str]:
        """`POST /v1/chat/completions` with `stream:true` — SSE stream.

        Called after `validate_chat_stream()` — `entry` and `backend` are already
        valid. `_resolve()` is NOT called again here because the Python generator
        only runs when `StreamingResponse` iterates it (after
        the 200 status has gone out) — calling `_resolve()` again here would produce
        a 200 + error event instead of a clean 503.

        Yields complete SSE lines (`data: {...}\\n\\n` then `data: [DONE]\\n\\n`).
        Used by `StreamingResponse(media_type="text/event-stream")` in app.py.

        Shape of each event:
          data: <JSON chat.completion.chunk>\\n\\n
        Termination:
          data: [DONE]\\n\\n

        Mid-stream error (BackendUnavailableError after the stream has started):
          data: {"error": {"message": ..., "type": "service_unavailable_error",
                            "code": "backend_unavailable"}}\\n\\n
          (then the generator stops — no [DONE] after an error)

        A backend that does not support generate_stream (NotImplementedError) is
        treated as unavailable (503-equivalent in the stream).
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

        # Opening chunk: role=assistant, content="" (OpenAI shape).
        yield _make_chunk(ChatCompletionChunkDelta(role="assistant", content=""))

        try:
            gen = backend.generate_stream(model=entry.model_id, messages=messages)
        except NotImplementedError:
            # Backend without streaming support: error event + stop.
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

        # Relay the content chunks.
        try:
            for content_chunk in gen:
                yield _make_chunk(ChatCompletionChunkDelta(content=content_chunk))
        except BackendUnavailableError as exc:
            # Network failure mid-stream: JSON error event, no [DONE].
            yield (
                f'data: {{"error": {{"message": {json.dumps(str(exc))}, '
                f'"type": "service_unavailable_error", '
                f'"code": "backend_unavailable"}}}}\n\n'
            )
            return

        # Final chunk: finish_reason="stop", empty delta.
        yield _make_chunk(ChatCompletionChunkDelta(content=""), finish_reason="stop")
        yield "data: [DONE]\n\n"

    def anonymize(self, req: AnonymizeRequest) -> AnonymizeResponse:
        """`POST /v1/anonymize` — routes to the backend of the requested model."""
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
