"""Clear errors of the serving contract — never a bare 500.

`ServingError` is translated into a JSON response by the FastAPI handler registered
in `jbr_inference/serving/app.py`, in an envelope close to the OpenAI error format
(`{"error": {"message", "type", "code"}}`). Documented deviation: `code` also
carries jbr-inference-specific values that do not exist in the OpenAI
API (`backend_unavailable`, `task_not_supported`) — model->backend
routing and mixed mode have no OpenAI equivalent.
"""

from typing import Any


class ServingError(Exception):
    """Clear HTTP error carried by the serving contract (never a bare 500)."""

    def __init__(self, status_code: int, message: str, *, error_type: str, code: str) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.message = message
        self.error_type = error_type
        self.code = code

    def to_body(self) -> dict[str, Any]:
        """JSON envelope of the error response (close to the OpenAI format)."""
        return {"error": {"message": self.message, "type": self.error_type, "code": self.code}}


def model_not_found(model_id: str) -> ServingError:
    """404 — `model_id` does not exist (or was discarded) in the registry."""
    return ServingError(
        404,
        f"The model '{model_id}' does not exist in the registry.",
        error_type="invalid_request_error",
        code="model_not_found",
    )


def task_not_supported(model_id: str, requested_task: str, actual_task: str) -> ServingError:
    """400 — the model exists but not for the requested task (e.g. chat on an anonymizer)."""
    return ServingError(
        400,
        f"Model '{model_id}' does not support task '{requested_task}' "
        f"(registered for task '{actual_task}').",
        error_type="invalid_request_error",
        code="task_not_supported",
    )


def backend_unavailable(backend_name: str) -> ServingError:
    """503 — the backend resolved by the registry is not wired or not ready.

    No native OpenAI code for this case (OpenAI does not route to heterogeneous
    local backends) — documented extension of the contract.
    """
    return ServingError(
        503,
        f"Backend '{backend_name}' is currently unavailable.",
        error_type="service_unavailable_error",
        code="backend_unavailable",
    )
