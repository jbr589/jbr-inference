"""Tests du routeur modèle->backend : dispatch, erreurs claires, dégradation."""

import pytest

from jbr_inference.models.registry import ModelRegistry
from jbr_inference.serving.backends.fake import FakeBackend
from jbr_inference.serving.errors import ServingError
from jbr_inference.serving.router import Router
from jbr_inference.serving.schemas import AnonymizeRequest, ChatCompletionRequest, ChatMessage


@pytest.fixture
def registry() -> ModelRegistry:
    return ModelRegistry.load()


@pytest.fixture
def router(registry: ModelRegistry) -> Router:
    return Router(registry=registry, backends={"fake": FakeBackend()})


def test_list_models_returns_registry_entries(router: Router) -> None:
    response = router.list_models()
    ids = {model.id for model in response.data}
    assert "fake-chat-7b" in ids
    assert "fake-anonymizer" in ids


def test_chat_routes_to_fake_backend(router: Router) -> None:
    req = ChatCompletionRequest(
        model="fake-chat-7b", messages=[ChatMessage(role="user", content="salut")]
    )
    response = router.chat(req)
    assert response.model == "fake-chat-7b"
    assert response.choices[0].message.role == "assistant"
    assert "salut" in response.choices[0].message.content


def test_anonymize_routes_to_fake_backend(router: Router) -> None:
    req = AnonymizeRequest(model="fake-anonymizer", text="Jean habite a Paris")
    response = router.anonymize(req)
    labels = {entity.label for entity in response.entities}
    assert "FAKE_PII" in labels
    assert "[REDACTED]" in response.anonymized_text


def test_unknown_model_raises_clear_error(router: Router) -> None:
    req = ChatCompletionRequest(
        model="does-not-exist", messages=[ChatMessage(role="user", content="hi")]
    )
    with pytest.raises(ServingError) as exc_info:
        router.chat(req)
    assert exc_info.value.status_code == 404
    assert exc_info.value.code == "model_not_found"


def test_task_mismatch_raises_clear_error(router: Router) -> None:
    # fake-chat-7b est enregistré pour `chat`, pas `anonymize`.
    req = AnonymizeRequest(model="fake-chat-7b", text="peu importe")
    with pytest.raises(ServingError) as exc_info:
        router.anonymize(req)
    assert exc_info.value.status_code == 400
    assert exc_info.value.code == "task_not_supported"


def test_unavailable_backend_raises_clear_error(registry: ModelRegistry) -> None:
    fake = FakeBackend(available=False)
    router = Router(registry=registry, backends={"fake": fake})
    req = ChatCompletionRequest(
        model="fake-chat-7b", messages=[ChatMessage(role="user", content="hi")]
    )
    with pytest.raises(ServingError) as exc_info:
        router.chat(req)
    assert exc_info.value.status_code == 503
    assert exc_info.value.code == "backend_unavailable"


def test_backend_missing_from_wiring_raises_clear_error(registry: ModelRegistry) -> None:
    # Le modèle gpu/npu existe dans le registre mais aucun backend correspondant
    # n'est câblé (cas réel tant que les adaptateurs GPU/NPU ne sont pas branchés).
    router = Router(registry=registry, backends={})
    req = ChatCompletionRequest(
        model="fake-chat-7b", messages=[ChatMessage(role="user", content="hi")]
    )
    with pytest.raises(ServingError) as exc_info:
        router.chat(req)
    assert exc_info.value.status_code == 503
    assert exc_info.value.code == "backend_unavailable"
