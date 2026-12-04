"""Tests du streaming SSE — offline, backend fake déterministe.

Couvre :
1. Flux SSE complet (chunks séquentiels + [DONE]) via le backend fake.
2. Contrat non-stream (stream:false / absent) **strictement inchangé** (non-régression V1).
3. Erreur mid-stream (BackendUnavailableError après le 1er chunk) -> event d'erreur SSE propre.
4. Erreur au démarrage (backend indisponible avant le 1er chunk) -> event d'erreur SSE propre.
5. Usage (reste à 0 en V1) — non-régression de la voie bloquante.

Commande : `uv run pytest tests/test_streaming.py -q -m "not gpu and not npu"`.
"""

from __future__ import annotations

import json

from fastapi.testclient import TestClient

from jbr_inference.models.registry import ModelRegistry
from jbr_inference.serving.app import create_app
from jbr_inference.serving.backends.fake import FakeBackend

_MODEL = "fake-chat-7b"
_MESSAGES_BONJOUR = [{"role": "user", "content": "bonjour"}]


def _client(*, available: bool = True, fail_mid_stream: bool = False) -> TestClient:
    registry = ModelRegistry.load()
    fake = FakeBackend(available=available, fail_mid_stream=fail_mid_stream)
    app = create_app(registry=registry, backends={"fake": fake})
    # `raise_server_exceptions=False` : on veut la réponse HTTP, pas que TestClient
    # releve les exceptions internes.
    return TestClient(app, raise_server_exceptions=False)


def _collect_sse_lines(client: TestClient, messages: list[dict], **extra: object) -> list[str]:
    """Collecte les lignes non-vides d'un flux SSE via une requete stream:true."""
    payload = {"model": _MODEL, "messages": messages, "stream": True, **extra}
    lines: list[str] = []
    with client.stream("POST", "/v1/chat/completions", json=payload) as resp:
        assert resp.status_code == 200
        for raw in resp.iter_lines():
            stripped = raw.strip()
            if stripped:
                lines.append(stripped)
    return lines


def _parse_chunks(lines: list[str]) -> list[dict]:
    """Parse les lignes `data: <JSON>` (sauf `data: [DONE]`) en dicts."""
    chunks = []
    for line in lines:
        if not line.startswith("data: "):
            continue
        data_str = line[len("data: ") :]
        if data_str == "[DONE]":
            continue
        chunks.append(json.loads(data_str))
    return chunks


# ---------------------------------------------------------------------------
# 1. Flux SSE complet
# ---------------------------------------------------------------------------


def test_stream_true_returns_text_event_stream() -> None:
    """La reponse porte `Content-Type: text/event-stream`."""
    client = _client()
    payload = {"model": _MODEL, "messages": _MESSAGES_BONJOUR, "stream": True}
    with client.stream("POST", "/v1/chat/completions", json=payload) as resp:
        assert resp.status_code == 200
        assert "text/event-stream" in resp.headers["content-type"]


def test_stream_yields_data_lines_and_done() -> None:
    """Le flux contient au moins un chunk de contenu et se termine par `data: [DONE]`."""
    client = _client()
    lines = _collect_sse_lines(client, _MESSAGES_BONJOUR)

    assert lines, "Le flux doit contenir au moins une ligne"
    last = lines[-1]
    assert last == "data: [DONE]", f"Derniere ligne attendue 'data: [DONE]', obtenu : {last!r}"

    # Au moins un chunk de contenu (hors chunk d'ouverture et chunk final).
    content_lines = [ln for ln in lines if ln.startswith("data: ") and ln != "data: [DONE]"]
    assert len(content_lines) >= 2, "Attendu au moins 2 chunks data (ouverture + contenu)"


def test_stream_chunks_are_valid_chat_completion_chunk() -> None:
    """Chaque `data:` line (sauf [DONE]) est un JSON `chat.completion.chunk` valide."""
    client = _client()
    messages = [{"role": "user", "content": "salut"}]
    lines = _collect_sse_lines(client, messages)
    chunks = _parse_chunks(lines)

    assert chunks, "Aucun chunk JSON trouve"
    for chunk in chunks:
        obj = chunk["object"]
        assert obj == "chat.completion.chunk", f"object inattendu: {obj!r}"
        assert chunk["model"] == _MODEL
        assert "choices" in chunk
        assert len(chunk["choices"]) == 1
        assert "delta" in chunk["choices"][0]

    # Premier chunk : role=assistant, content=""
    first = chunks[0]
    assert first["choices"][0]["delta"].get("role") == "assistant"

    # Contenu agrege : doit reconstituer la reponse fake.
    aggregated = "".join(c["choices"][0]["delta"].get("content") or "" for c in chunks)
    assert "salut" in aggregated or "[fake:" in aggregated


def test_stream_reconstructs_full_response() -> None:
    """Les chunks agreges reconstituent la reponse fake complete."""
    prompt = "reconstruct me"
    client = _client()
    expected = f"[fake:{_MODEL}] echo: {prompt}"

    messages = [{"role": "user", "content": prompt}]
    lines = _collect_sse_lines(client, messages)
    chunks = _parse_chunks(lines)

    content_parts = [c["choices"][0]["delta"].get("content") or "" for c in chunks]
    assert "".join(content_parts) == expected


# ---------------------------------------------------------------------------
# 2. Non-regression V1 (stream:false / absent)
# ---------------------------------------------------------------------------


def test_stream_false_returns_blocking_response() -> None:
    """stream:false -> reponse JSON bloquante V1, inchangee."""
    client = _client()
    payload = {
        "model": _MODEL,
        "messages": [{"role": "user", "content": "bonjour"}],
        "stream": False,
    }
    resp = client.post("/v1/chat/completions", json=payload)
    assert resp.status_code == 200
    body = resp.json()
    assert body["object"] == "chat.completion"
    assert body["choices"][0]["message"]["role"] == "assistant"
    assert "bonjour" in body["choices"][0]["message"]["content"]


def test_stream_absent_returns_blocking_response() -> None:
    """stream absent -> reponse JSON bloquante V1, inchangee."""
    client = _client()
    resp = client.post(
        "/v1/chat/completions",
        json={"model": _MODEL, "messages": [{"role": "user", "content": "salut"}]},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["object"] == "chat.completion"
    assert body["usage"]["prompt_tokens"] == 0  # Usage toujours a 0 en V1.


def test_stream_false_usage_zero_unchanged() -> None:
    """Non-regression : usage reste a zero en V1 (hors perimetre du streaming)."""
    client = _client()
    payload = {
        "model": _MODEL,
        "messages": [{"role": "user", "content": "hi"}],
        "stream": False,
    }
    resp = client.post("/v1/chat/completions", json=payload)
    assert resp.status_code == 200
    usage = resp.json()["usage"]
    assert usage == {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}


# ---------------------------------------------------------------------------
# 3. Erreur mid-stream
# ---------------------------------------------------------------------------


def test_stream_mid_stream_error_emits_sse_error_event() -> None:
    """Panne reseau mid-stream -> event SSE d'erreur JSON (pas de [DONE], flux propre)."""
    client = _client(fail_mid_stream=True)
    messages = [{"role": "user", "content": "test"}]
    payload = {"model": _MODEL, "messages": messages, "stream": True}
    lines: list[str] = []
    with client.stream("POST", "/v1/chat/completions", json=payload) as resp:
        assert resp.status_code == 200  # Flux deja commence -> toujours 200.
        for raw in resp.iter_lines():
            stripped = raw.strip()
            if stripped:
                lines.append(stripped)

    # Ne doit PAS se terminer par [DONE] (panne -> pas de terminaison normale).
    assert lines[-1] != "data: [DONE]", "Une erreur mid-stream ne doit pas emettre [DONE]"

    # Doit contenir au moins un event SSE de contenu (avant la panne).
    content_lines = [ln for ln in lines if ln.startswith("data: ") and ln != "data: [DONE]"]
    assert content_lines, "Attendu au moins un chunk avant la panne"

    # Le dernier event doit etre un JSON d'erreur.
    last_data = lines[-1][len("data: ") :]
    err = json.loads(last_data)
    assert "error" in err, f"Event d'erreur attendu, obtenu : {last_data!r}"
    assert err["error"]["code"] == "backend_unavailable"
    assert err["error"]["type"] == "service_unavailable_error"


# ---------------------------------------------------------------------------
# 4. Erreur au demarrage (backend indisponible avant le 1er chunk)
# ---------------------------------------------------------------------------


def test_stream_backend_unavailable_returns_503() -> None:
    """Backend indisponible -> 503 JSON (detecte en _resolve avant le debut du flux)."""
    client = _client(available=False)
    payload = {
        "model": _MODEL,
        "messages": [{"role": "user", "content": "hi"}],
        "stream": True,
    }
    # On utilise client.post (non-stream) pour lire le body JSON du 503.
    # validate_chat_stream() leve ServingError AVANT la creation du StreamingResponse,
    # donc FastAPI retourne un vrai 503 JSON (pas un flux SSE).
    resp = client.post("/v1/chat/completions", json=payload)
    assert resp.status_code == 503
    body = resp.json()
    assert body["error"]["code"] == "backend_unavailable"


# ---------------------------------------------------------------------------
# 5. Content-type non-stream inchange
# ---------------------------------------------------------------------------


def test_non_stream_content_type_is_json() -> None:
    """Non-stream -> Content-Type application/json (inchange V1)."""
    client = _client()
    resp = client.post(
        "/v1/chat/completions",
        json={"model": _MODEL, "messages": [{"role": "user", "content": "test"}]},
    )
    assert resp.status_code == 200
    assert "application/json" in resp.headers["content-type"]
