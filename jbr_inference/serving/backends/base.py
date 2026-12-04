"""Protocole `Backend` — l'interface neutre que tout backend implémente.

`jbr_inference/serving/router.py` ne connaît QUE ce protocole, jamais un backend concret
(GPU llama.cpp-server, NPU OpenVINO, ou `FakeBackend` ici même).
Aucun import de `jbr_inference/backends/gpu/` ni `jbr_inference/backends/npu/` n'a sa place dans ce
paquet
`serving/` — le zéro couplage croisé est structurel, pas juste documenté.
"""

from collections.abc import Iterator
from typing import Any, Protocol


class BackendUnavailableError(RuntimeError):
    """Levée par un backend invoqué alors qu'il est indisponible.

    Le routeur vérifie `health()` avant de dispatcher (chemin nominal), mais un
    backend peut aussi lever cette exception directement depuis `generate`/`run`
    ou depuis `generate_stream` (ex. perte de connexion pendant le flux réseau
    vers un backend réel) — le routeur la traduit en erreur 503 claire
    (`jbr_inference/serving/errors.py`), jamais un 500 nu.
    """


class Backend(Protocol):
    """Interface neutre implémentée par tout backend (fake, gpu, npu).

    - `generate` sert la tâche `chat` en mode bloquant (retourne un message
      `{"role": "assistant", "content": str}`).
    - `generate_stream` sert la tâche `chat` en mode streaming SSE : retourne
      un `Iterator[str]` de chunks de contenu bruts (le texte seulement, sans
      enveloppe JSON — le routeur construit les events SSE). La méthode est
      **optionnelle** : un backend qui ne l'implémente pas lève
      `NotImplementedError`, que le routeur traduit en `BackendUnavailableError`
      (503) — jamais une perte silencieuse. Seule la voie `generate_stream`
      déclenche un flux SSE ; `generate` reste **strictement inchangé** pour la
      rétro-compat du contrat V1 (`stream:false`).
    - `run` sert les tâches non-chat (ex. `anonymize`) — payload et retour
      spécifiques à la tâche, opaques pour le routeur.
    - `health` / `available_models` permettent au routeur de vérifier la
      disponibilité et l'inventaire réel d'un backend avant de dispatcher.
    """

    def health(self) -> bool:
        """True si le backend est disponible et prêt à servir des requêtes."""
        ...

    def available_models(self) -> list[str]:
        """Identifiants de modèles que CE backend peut effectivement servir."""
        ...

    def generate(
        self, *, model: str, messages: list[dict[str, str]], **params: Any
    ) -> dict[str, Any]:
        """Génère une réponse de chat bloquante pour `model` à partir de `messages`.

        Retourne `{"role": "assistant", "content": str}`.
        Contrat V1 : appelé ssi `stream` est absent ou `False` — inchangé.
        """
        ...

    def generate_stream(
        self, *, model: str, messages: list[dict[str, str]], **params: Any
    ) -> Iterator[str]:
        """Génère une réponse de chat en streaming pour `model`.

        Yield des chunks de contenu bruts (str). Le dernier yield doit être suivi
        d'un arrêt naturel du générateur (le routeur ajoute `data: [DONE]`).
        Peut lever `BackendUnavailableError` à tout moment (y compris mid-stream)
        si la connexion vers le backend aval est perdue — le routeur termine le
        flux proprement.

        Méthode optionnelle : un backend qui ne supporte pas le streaming lève
        `NotImplementedError`.
        """
        ...

    def run(self, *, model: str, task: str, payload: dict[str, Any]) -> dict[str, Any]:
        """Exécute une tâche non-chat (ex. `anonymize`) pour `model`."""
        ...
