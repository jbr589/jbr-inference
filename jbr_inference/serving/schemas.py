"""Pydantic schemas of the serving API (including SSE streaming).

`/v1/models` and `/v1/chat/completions` follow the OpenAI shape (`model` field,
`choices[].message`, `object`/`data` envelope). `/v1/anonymize` is a
jbr-inference-specific endpoint (the NER/anonymisation encoder task has no
equivalent in the OpenAI API) — minimal but documented schema, same spirit
(`model` as input, typed structured response).

SSE streaming:
- `ChatCompletionRequest.stream`: optional bool (default None ≡ False).
  `stream:false`/absent => V1 blocking path, **strictly unchanged**.
  `stream:true` => `text/event-stream` SSE stream of `chat.completion.chunk`.
- `ChatCompletionChunkDelta` / `ChatCompletionChunkChoice` / `ChatCompletionChunk`:
  OpenAI shape of each SSE event.
  Documented deviation: `usage` absent from chunks (token counting out of scope
  for V1, flagged as debt — consistent with the blocking path's `Usage(0,0,0)`).
"""

from typing import Literal

from pydantic import BaseModel

# --- Chat (OpenAI-compatible) ------------------------------------------------------


class ChatMessage(BaseModel):
    role: Literal["system", "user", "assistant"]
    content: str


class ChatCompletionRequest(BaseModel):
    model: str
    messages: list[ChatMessage]
    temperature: float | None = None
    max_tokens: int | None = None
    # SSE streaming.
    # `stream:true` => `text/event-stream` SSE stream of `chat.completion.chunk` chunks.
    # `stream:false`/absent => blocking response, **strictly unchanged** (V1 backward-compatible).
    stream: bool | None = None


class ChatCompletionChoice(BaseModel):
    index: int
    message: ChatMessage
    finish_reason: str


class Usage(BaseModel):
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int


class ChatCompletionResponse(BaseModel):
    id: str
    object: Literal["chat.completion"] = "chat.completion"
    created: int
    model: str
    choices: list[ChatCompletionChoice]
    usage: Usage


# --- SSE chat streaming — OpenAI `chat.completion.chunk` shape -----------
#
# Documented deviations:
# - `usage` absent from chunks (V1 — token counting out of scope, explicit debt).
# - `finish_reason` is None except in the final chunk (empty chunk, delta.content="").
#   Shape identical to the llama.cpp-server/OpenAI format.


class ChatCompletionChunkDelta(BaseModel):
    """`delta` sub-object of each SSE chunk.

    First chunk: `role="assistant"`, `content=""`.
    Content chunks: `role` absent (None), `content=<partial text>`.
    Final chunk: `role` absent, `content=""` (followed by `data: [DONE]`).
    """

    role: str | None = None
    content: str | None = None


class ChatCompletionChunkChoice(BaseModel):
    index: int
    delta: ChatCompletionChunkDelta
    finish_reason: str | None = None


class ChatCompletionChunk(BaseModel):
    id: str
    object: Literal["chat.completion.chunk"] = "chat.completion.chunk"
    created: int
    model: str
    choices: list[ChatCompletionChunkChoice]


# --- Models (OpenAI-compatible) ----------------------------------------------------


class ModelInfo(BaseModel):
    id: str
    object: Literal["model"] = "model"
    # Documented deviation: OpenAI carries the organisation that owns the model;
    # here `owned_by` carries the backend that serves it (gpu|npu|fake) — this is
    # the useful information of this routing contract.
    owned_by: str
    # Documented deviation: additional field absent from the OpenAI API.
    # `loaded` = the backend is healthy (`health()==True`) AND `model_id` appears
    # in `backend.available_models()`. `unloaded` otherwise (backend absent, down,
    # or model not yet activated via POST /admin/models/activate).
    # Computed by `router.list_models()` from the neutral `Backend` protocol
    # — the router never imports a concrete backend (zero coupling preserved).
    status: Literal["loaded", "unloaded"] = "unloaded"


class ModelsListResponse(BaseModel):
    object: Literal["list"] = "list"
    data: list[ModelInfo]


# --- Anonymize (jbr-inference-specific endpoint, NPU encoder task) ---------------


class AnonymizeRequest(BaseModel):
    model: str
    text: str


class AnonymizeEntity(BaseModel):
    text: str
    label: str
    start: int
    end: int


class AnonymizeResponse(BaseModel):
    model: str
    entities: list[AnonymizeEntity]
    anonymized_text: str
