"""`Backend` protocol — the neutral interface every backend implements.

`jbr_inference/serving/router.py` knows ONLY this protocol, never a concrete backend
(GPU llama.cpp-server, NPU OpenVINO, or `FakeBackend` right here).
No import of `jbr_inference/backends/gpu/` or `jbr_inference/backends/npu/` belongs in this
`serving/` package — zero cross-coupling is structural, not just documented.
"""

from collections.abc import Iterator
from typing import Any, Protocol


class BackendUnavailableError(RuntimeError):
    """Raised by a backend invoked while it is unavailable.

    The router checks `health()` before dispatching (nominal path), but a
    backend can also raise this exception directly from `generate`/`run`
    or from `generate_stream` (e.g. connection lost during the network stream
    to a real backend) — the router translates it into a clear 503 error
    (`jbr_inference/serving/errors.py`), never a bare 500.
    """


class Backend(Protocol):
    """Neutral interface implemented by every backend (fake, gpu, npu).

    - `generate` serves the `chat` task in blocking mode (returns a message
      `{"role": "assistant", "content": str}`).
    - `generate_stream` serves the `chat` task in SSE streaming mode: returns
      an `Iterator[str]` of raw content chunks (the text only, without a
      JSON envelope — the router builds the SSE events). The method is
      **optional**: a backend that does not implement it raises
      `NotImplementedError`, which the router translates into `BackendUnavailableError`
      (503) — never a silent loss. Only the `generate_stream` path
      triggers an SSE stream; `generate` remains **strictly unchanged** for
      backward compatibility with the V1 contract (`stream:false`).
    - `run` serves non-chat tasks (e.g. `anonymize`) — payload and return
      specific to the task, opaque to the router.
    - `health` / `available_models` let the router check a backend's
      availability and real inventory before dispatching.
    """

    def health(self) -> bool:
        """True if the backend is available and ready to serve requests."""
        ...

    def available_models(self) -> list[str]:
        """Model identifiers that THIS backend can actually serve."""
        ...

    def generate(
        self, *, model: str, messages: list[dict[str, str]], **params: Any
    ) -> dict[str, Any]:
        """Generate a blocking chat response for `model` from `messages`.

        Returns `{"role": "assistant", "content": str}`.
        V1 contract: called iff `stream` is absent or `False` — unchanged.
        """
        ...

    def generate_stream(
        self, *, model: str, messages: list[dict[str, str]], **params: Any
    ) -> Iterator[str]:
        """Generate a streaming chat response for `model`.

        Yields raw content chunks (str). The last yield must be followed
        by a natural end of the generator (the router adds `data: [DONE]`).
        May raise `BackendUnavailableError` at any time (including mid-stream)
        if the connection to the downstream backend is lost — the router ends the
        stream cleanly.

        Optional method: a backend that does not support streaming raises
        `NotImplementedError`.
        """
        ...

    def run(self, *, model: str, task: str, payload: dict[str, Any]) -> dict[str, Any]:
        """Run a non-chat task (e.g. `anonymize`) for `model`."""
        ...
