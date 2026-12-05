"""Tests of the HTTP surface (OpenAI-compatible contract) via the fake backend."""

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
    """Test backend: `health()` OK, but `generate` raises an unanticipated
    raw exception (e.g. `httpx.ConnectError` from a real backend) — never
    a `BackendUnavailableError`/`ServingError`. Exercises the defence in
    depth of `jbr_inference/serving/app.py`."""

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
        json={"model": "fake-chat-7b", "messages": [{"role": "user", "content": "hello"}]},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["object"] == "chat.completion"
    assert body["model"] == "fake-chat-7b"
    assert body["choices"][0]["message"]["role"] == "assistant"
    assert "hello" in body["choices"][0]["message"]["content"]


def test_anonymize_http() -> None:
    client = _client()
    # French input: the NER model is French-language.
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
    # French input: the NER model is French-language.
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
    """A raw (non-`ServingError`) exception raised
    by a backend (e.g. a real `httpx.ConnectError`) must stay inside
    the contract's `{"error": {...}}` envelope, never a bare Starlette 500.

    `raise_server_exceptions=False`: without this catch-all handler, the exception
    would propagate as is to the test client (TestClient re-raises it by
    default) instead of producing an HTTP response — disabling it here
    is possible ONLY because `jbr_inference/serving/app.py` now has a handler
    registered for `Exception`.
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
