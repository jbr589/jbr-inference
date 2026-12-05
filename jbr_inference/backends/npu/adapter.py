"""NPU backend adapter: implements the `Backend` protocol.

IDENTICAL pattern to `jbr_inference/backends/gpu/adapter.py`: **HTTP proxy** integration mode,
never direct embedding of `openvino`/`tokenizers`. `OpenVinoNpuBackend` depends only on
`httpx` (already a BASE dependency of the project), so it imports without error in the
base venv (the one of `jbr_inference.serving`, and of CI), which never has OpenVINO. The real
service (`jbr_inference/backends/npu/server.py`) runs in a separate process (native Windows
today, started through the `powershell.exe`/`cmd.exe` interop; see
`jbr_inference/backends/npu/README.md`), never embedded in this process.
`jbr_inference/serving/app.py` wires `OpenVinoNpuBackend()` by default: offline (CI, no NPU
service started), `health()` returns `False` (connection refused) → the router answers
503 `backend_unavailable`, never an import error nor a crash at app start-up.

Zero cross-coupling: this module never imports, and never will import, anything under
`jbr_inference/backends/gpu/` (checked by
`tests/test_npu_backend.py::test_backends_npu_never_imports_gpu`, symmetric to the
inverse test `tests/test_gpu_backend.py::test_backends_gpu_never_imports_npu`).
"""

from __future__ import annotations

from typing import Any

import httpx

from jbr_inference.backends.npu.config import NpuBackendConfig
from jbr_inference.serving.backends.base import BackendUnavailableError


class OpenVinoNpuBackend:
    """NPU backend: proxies over HTTP to an already running `jbr_inference/backends/npu/server.py`.

    Implements the `Backend` protocol (`jbr_inference/serving/backends/base.py`): the router
    knows only this interface, never OpenVINO directly. Serves ONLY the `anonymize`
    task via `run()`; `generate()` raises `NotImplementedError` (symmetric to
    `LlamaCppGpuBackend.run()` for the `chat` task, see `jbr_inference/models/registry.toml`).
    """

    name = "npu"

    def __init__(
        self,
        config: NpuBackendConfig | None = None,
        *,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self._config = config or NpuBackendConfig.from_env()
        self._client = httpx.Client(
            base_url=self._config.base_url,
            timeout=self._config.request_timeout_s,
            transport=transport,
        )

    def health(self) -> bool:
        """True if the NPU service answers 200 on `/health`; never raises."""
        try:
            resp = self._client.get("/health")
        except httpx.HTTPError:
            return False
        return resp.status_code == 200

    def available_models(self) -> list[str]:
        """Model actually served by THIS service (real introspection via
        `/health`, not a hard-coded value: the service serves only one at a time)."""
        try:
            resp = self._client.get("/health")
            resp.raise_for_status()
        except httpx.HTTPError as exc:
            raise BackendUnavailableError(
                f"NPU service unreachable at {self._config.base_url}: {exc}"
            ) from exc
        return [resp.json()["model_id"]]

    def generate(
        self, *, model: str, messages: list[dict[str, str]], **params: Any
    ) -> dict[str, Any]:
        """The NPU backend serves only `anonymize` via `run()` (see
        `jbr_inference/models/registry.toml`); the router already rejects any other `task` before
        reaching this point (`task_not_supported`, 400). Defensive raise if ever
        invoked directly."""
        raise NotImplementedError(
            f"OpenVinoNpuBackend only serves task 'anonymize' via run() (got model={model!r})"
        )

    def run(self, *, model: str, task: str, payload: dict[str, Any]) -> dict[str, Any]:
        """Real `POST /anonymize`: turns any network failure into
        `BackendUnavailableError` (the router maps it to a clear 503, never a bare 500;
        same defence in depth as the GPU backend)."""
        try:
            resp = self._client.post("/anonymize", json={"text": payload["text"]})
            resp.raise_for_status()
        except httpx.HTTPError as exc:
            raise BackendUnavailableError(
                f"NPU service unreachable or errored at {self._config.base_url}: {exc}"
            ) from exc
        data = resp.json()
        return {"entities": data["entities"], "anonymized_text": data["anonymized_text"]}
