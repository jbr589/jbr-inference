"""Erreurs claires du contrat serving — jamais un 500 nu.

`ServingError` est traduite en réponse JSON par le handler FastAPI enregistré
dans `jbr_inference/serving/app.py`, dans une enveloppe proche du format d'erreur OpenAI
(`{"error": {"message", "type", "code"}}`). Écart documenté : `code` porte
aussi des valeurs propres à jbr-inference qui n'existent pas dans l'API
OpenAI (`backend_unavailable`, `task_not_supported`) — le routage
modèle->backend et le mode mixte n'ont pas d'équivalent côté OpenAI.
"""

from typing import Any


class ServingError(Exception):
    """Erreur HTTP claire portée par le contrat serving (jamais un 500 nu)."""

    def __init__(self, status_code: int, message: str, *, error_type: str, code: str) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.message = message
        self.error_type = error_type
        self.code = code

    def to_body(self) -> dict[str, Any]:
        """Enveloppe JSON de la réponse d'erreur (proche du format OpenAI)."""
        return {"error": {"message": self.message, "type": self.error_type, "code": self.code}}


def model_not_found(model_id: str) -> ServingError:
    """404 — `model_id` n'existe pas (ou a été écarté) dans le registre."""
    return ServingError(
        404,
        f"The model '{model_id}' does not exist in the registry.",
        error_type="invalid_request_error",
        code="model_not_found",
    )


def task_not_supported(model_id: str, requested_task: str, actual_task: str) -> ServingError:
    """400 — le modèle existe mais pas pour la tâche demandée (ex. chat sur un anonymizer)."""
    return ServingError(
        400,
        f"Model '{model_id}' does not support task '{requested_task}' "
        f"(registered for task '{actual_task}').",
        error_type="invalid_request_error",
        code="task_not_supported",
    )


def backend_unavailable(backend_name: str) -> ServingError:
    """503 — le backend résolu par le registre n'est pas câblé ou n'est pas prêt.

    Pas de code OpenAI natif pour ce cas (OpenAI ne route pas vers des backends
    locaux hétérogènes) — extension documentée du contrat.
    """
    return ServingError(
        503,
        f"Backend '{backend_name}' is currently unavailable.",
        error_type="service_unavailable_error",
        code="backend_unavailable",
    )
