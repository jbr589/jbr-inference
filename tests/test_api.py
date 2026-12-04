"""Tests de la surface HTTP (contrat OpenAI-compat) via le backend fake."""

from typing import Any

from fastapi.testclient import TestClient

from jbr_inference.models.registry import ModelRegistry
from jbr_inference.serving.app import create_app
from jbr_inference.serving.backends.fake import FakeBackend


def _client(*, fake_available: bool = True) -> TestClient:
    registry = ModelRegistry.load()
    fake = FakeBackend(available=fake_available)
    app = create_app(registry=registry, backends={"fake": fake})
    return TestClient(app)


class _RawlyExplodingBackend:
    """Backend de test : `health()` OK, mais `generate` lève une exception
    brute non anticipée (ex. `httpx.ConnectError` d'un backend réel) — jamais
    un `BackendUnavailableError`/`ServingError`. Exerce la défense en
    profondeur de `jbr_inference/serving/app.py`."""

    name = "raw-explode"

    def health(self) -> bool:
        return True

    def available_models(self) -> list[str]:
        return ["fake-chat-7b"]

    def generate(
        self, *, model: str, messages: list[dict[str, str]], **params: Any
    ) -> dict[str, Any]:
        raise ConnectionError("simulated raw network failure, not a ServingError")

    def run(self, *, model: str, task: str, payload: dict[str, Any]) -> dict[str, Any]:
        raise ConnectionError("simulated raw network failure, not a ServingError")


def test_list_models_http() -> None:
    client = _client()
    resp = client.get("/v1/models")
    assert resp.status_code == 200
    body = resp.json()
    assert body["object"] == "list"
    assert any(model["id"] == "fake-chat-7b" for model in body["data"])


def test_chat_completions_http() -> None:
    client = _client()
    resp = client.post(
        "/v1/chat/completions",
        json={"model": "fake-chat-7b", "messages": [{"role": "user", "content": "bonjour"}]},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["object"] == "chat.completion"
    assert body["model"] == "fake-chat-7b"
    assert body["choices"][0]["message"]["role"] == "assistant"
    assert "bonjour" in body["choices"][0]["message"]["content"]


def test_anonymize_http() -> None:
    client = _client()
    resp = client.post(
        "/v1/anonymize", json={"model": "fake-anonymizer", "text": "Jean vit a Paris"}
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["entities"]
    assert "[REDACTED]" in body["anonymized_text"]


def test_unknown_model_http_returns_4xx_not_500() -> None:
    client = _client()
    resp = client.post(
        "/v1/chat/completions",
        json={"model": "does-not-exist", "messages": [{"role": "user", "content": "hi"}]},
    )
    assert resp.status_code == 404
    assert resp.json()["error"]["code"] == "model_not_found"


def test_task_mismatch_http_returns_4xx() -> None:
    client = _client()
    resp = client.post("/v1/anonymize", json={"model": "fake-chat-7b", "text": "peu importe"})
    assert resp.status_code == 400
    assert resp.json()["error"]["code"] == "task_not_supported"


def test_backend_unavailable_http_returns_503() -> None:
    client = _client(fake_available=False)
    resp = client.post(
        "/v1/chat/completions",
        json={"model": "fake-chat-7b", "messages": [{"role": "user", "content": "hi"}]},
    )
    assert resp.status_code == 503
    assert resp.json()["error"]["code"] == "backend_unavailable"


def test_raw_backend_exception_never_returns_bare_500() -> None:
    """Une exception brute (non-`ServingError`) levée
    par un backend (ex. `httpx.ConnectError` réel) doit rester dans
    l'enveloppe `{"error": {...}}` du contrat, jamais un 500 nu Starlette.

    `raise_server_exceptions=False` : sans ce handler catch-all, l'exception
    remonterait telle quelle au client de test (TestClient la relève par
    défaut) au lieu de produire une réponse HTTP — la désactivation ici
    n'est possible QUE parce que `jbr_inference/serving/app.py` a maintenant un handler
    enregistré pour `Exception`.
    """
    registry = ModelRegistry.load()
    app = create_app(registry=registry, backends={"fake": _RawlyExplodingBackend()})
    client = TestClient(app, raise_server_exceptions=False)
    resp = client.post(
        "/v1/chat/completions",
        json={"model": "fake-chat-7b", "messages": [{"role": "user", "content": "hi"}]},
    )
    assert resp.status_code == 500
    body = resp.json()
    assert body["error"]["code"] == "internal_error"
    assert body["error"]["type"] == "internal_error"
