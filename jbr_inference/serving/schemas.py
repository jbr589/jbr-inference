"""Schémas pydantic de l'API serving (dont le streaming SSE).

`/v1/models` et `/v1/chat/completions` suivent la forme OpenAI (champ `model`,
`choices[].message`, enveloppe `object`/`data`). `/v1/anonymize` est un
endpoint propre à jbr-inference (la tâche encodeur NER/anonymisation n'a pas
d'équivalent dans l'API OpenAI) — schéma minimal mais documenté, même esprit
(`model` en entrée, réponse structurée typée).

Streaming SSE :
- `ChatCompletionRequest.stream` : bool optionnel (défaut None ≡ False).
  `stream:false`/absent ⇒ voie bloquante V1 **strictement inchangée**.
  `stream:true` ⇒ flux SSE `text/event-stream` de `chat.completion.chunk`.
- `ChatCompletionChunkDelta` / `ChatCompletionChunkChoice` / `ChatCompletionChunk` :
  forme OpenAI de chaque event SSE.
  Écart documenté : `usage` absent des chunks (comptage de tokens hors périmètre
  V1, marqué dette — cohérent avec `Usage(0,0,0)` du chemin bloquant).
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
    # Streaming SSE.
    # `stream:true` ⇒ flux SSE `text/event-stream` de chunks `chat.completion.chunk`.
    # `stream:false`/absent ⇒ réponse bloquante **strictement inchangée** (rétro-compat V1).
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


# --- Chat streaming SSE — forme OpenAI `chat.completion.chunk` -----------
#
# Écarts documentés :
# - `usage` absent des chunks (V1 — comptage de tokens hors périmètre, dette explicite).
# - `finish_reason` est None sauf dans le chunk final (chunk vide, delta.content="").
#   Forme respectée identique au format llama.cpp-server/OpenAI.


class ChatCompletionChunkDelta(BaseModel):
    """Sous-objet `delta` de chaque chunk SSE.

    Premier chunk : `role="assistant"`, `content=""`.
    Chunks de contenu : `role` absent (None), `content=<texte partiel>`.
    Chunk final : `role` absent, `content=""` (suivi de `data: [DONE]`).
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
    # Écart documenté : OpenAI porte l'organisation propriétaire du modèle ;
    # ici `owned_by` porte le backend qui le sert (gpu|npu|fake) — c'est
    # l'information utile de ce contrat de routage.
    owned_by: str
    # Écart documenté : champ additionnel absent de l'API OpenAI.
    # `loaded` = le backend est sain (`health()==True`) ET `model_id` figure
    # dans `backend.available_models()`. `unloaded` sinon (backend absent, en
    # panne, ou modèle non encore activé via POST /admin/models/activate).
    # Calculé par `router.list_models()` à partir du protocole `Backend` neutre
    # — le router n'importe jamais un backend concret (zéro couplage préservé).
    status: Literal["loaded", "unloaded"] = "unloaded"


class ModelsListResponse(BaseModel):
    object: Literal["list"] = "list"
    data: list[ModelInfo]


# --- Anonymize (endpoint propre à jbr-inference, tâche encodeur NPU) ---------------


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
