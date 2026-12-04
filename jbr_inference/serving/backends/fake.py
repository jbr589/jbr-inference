"""Backend fake — implémentation en mémoire du protocole `Backend`.

Actif par défaut en tests/CI : aucun réseau, aucun calcul réel, réponses
**déterministes** (jamais aléatoires) pour que les tests du contrat restent
stables. C'est ce qui rend le contrat commun testable hors-ligne — la CI
n'appelle jamais un backend réel (GPU/NPU).

Streaming — `generate_stream` : yield des chunks de contenu mot par mot, flux
déterministe (tokens = mots de la réponse fake) pour que les tests offline
vérifient : séquence de chunks + terminaison + erreur mid-stream.
"""

import re
from collections.abc import Iterator
from typing import Any

from jbr_inference.serving.backends.base import BackendUnavailableError

# Heuristique jouet pour l'anonymisation factice : tout mot commençant par une
# majuscule (hors début de phrase, non distingué ici — c'est un FAKE, pas une
# vraie NER) est traité comme une entité à caviarder. Suffisant pour exercer le
# contrat (entités + span + texte anonymisé) sans dépendance à un vrai modèle.
_FAKE_ENTITY_PATTERN = re.compile(r"\b[A-Z][a-zA-Z]+\b")


class FakeBackend:
    """Backend déterministe en mémoire (implémente le protocole `Backend`).

    `set_available(False)` simule une indisponibilité — utilisé par les tests
    du routeur/API pour exercer la dégradation maîtrisée (503, jamais un 500 nu).

    `fail_mid_stream=True` : health() OK, generate_stream() démarre puis lève
    `BackendUnavailableError` après le premier chunk — simule une panne réseau
    mid-stream pour les tests d'erreur mid-stream.
    """

    name = "fake"

    def __init__(self, *, available: bool = True, fail_mid_stream: bool = False) -> None:
        self._available = available
        self._fail_mid_stream = fail_mid_stream

    def set_available(self, available: bool) -> None:
        """Bascule la disponibilité simulée (tests de dégradation)."""
        self._available = available

    def health(self) -> bool:
        return self._available

    def available_models(self) -> list[str]:
        return ["fake-chat-7b", "fake-anonymizer"]

    def generate(
        self, *, model: str, messages: list[dict[str, str]], **params: Any
    ) -> dict[str, Any]:
        if not self._available:
            raise BackendUnavailableError(f"fake backend unavailable (model={model!r})")
        last_user_content = next(
            (m["content"] for m in reversed(messages) if m.get("role") == "user"), ""
        )
        return {"role": "assistant", "content": f"[fake:{model}] echo: {last_user_content}"}

    def generate_stream(
        self, *, model: str, messages: list[dict[str, str]], **params: Any
    ) -> Iterator[str]:
        """Flux déterministe mot par mot de la réponse fake.

        Yield des chunks de contenu bruts (str). Si `fail_mid_stream=True`,
        lève `BackendUnavailableError` après le premier chunk — simule une
        panne réseau mid-stream pour les tests.
        """
        if not self._available:
            raise BackendUnavailableError(f"fake backend unavailable (model={model!r})")
        last_user_content = next(
            (m["content"] for m in reversed(messages) if m.get("role") == "user"), ""
        )
        full_response = f"[fake:{model}] echo: {last_user_content}"
        # Découpe mot par mot pour produire plusieurs chunks (flux déterministe).
        words = full_response.split(" ")
        for i, word in enumerate(words):
            chunk = word if i == 0 else f" {word}"
            yield chunk
            if self._fail_mid_stream and i == 0:
                raise BackendUnavailableError(f"fake mid-stream failure (model={model!r})")

    def run(self, *, model: str, task: str, payload: dict[str, Any]) -> dict[str, Any]:
        if not self._available:
            raise BackendUnavailableError(f"fake backend unavailable (model={model!r})")
        if task != "anonymize":
            raise ValueError(f"FakeBackend does not support task {task!r}")
        text = payload.get("text", "")
        entities = [
            {"text": m.group(), "label": "FAKE_PII", "start": m.start(), "end": m.end()}
            for m in _FAKE_ENTITY_PATTERN.finditer(text)
        ]
        anonymized_text = _FAKE_ENTITY_PATTERN.sub("[REDACTED]", text)
        return {"entities": entities, "anonymized_text": anonymized_text}
