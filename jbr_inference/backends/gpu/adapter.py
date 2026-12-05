"""GPU backend adapter: implements the `Backend` protocol.

Integration mode CHOSEN: **HTTP proxy**, never direct embedding of
`llama_cpp`. `LlamaCppGpuBackend` depends only on `httpx` (already a base
dependency of the project) and proxies every call to a llama.cpp-server (via
`llama-cpp-python[server]`, see `jbr_inference/backends/gpu/server.py`) already started in
a separate subprocess, in the dedicated `.venv-gpu` venv. Structural consequence:
this class imports without error from the BASE venv (the one of `jbr_inference.serving`,
and of CI): it never needs `llama_cpp` or CUDA at import time, only at the
time of a real network call. This is what lets
`jbr_inference/serving/app.py` wire this backend by default without coupling the base venv
to CUDA: offline (CI, no GPU server started), `health()` returns
`False` and the router answers 503 `backend_unavailable`: never an import
error, never a venv coupling.

`generate_stream`:
- Opens a streamed SSE connection (`httpx.stream`) to the llama.cpp-server
  with `stream: true` (it natively emits OpenAI-compatible SSE).
- Relays chunk by chunk without buffering: each `data: {...}` line is parsed,
  its `delta.content` is extracted and yielded to the router.
- `data: [DONE]` marks the end: the generator stops cleanly.
- Any `httpx.HTTPError` becomes a `BackendUnavailableError` (including a
  network failure mid-stream).

Zero cross-coupling: this module never imports, and never will import, anything under
`jbr_inference/backends/npu/` (checked by
`tests/test_gpu_backend.py::test_backends_gpu_never_imports_npu`).
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from typing import Any

import httpx

from jbr_inference.backends.gpu.config import GpuBackendConfig
from jbr_inference.serving.backends.base import BackendUnavailableError


class LlamaCppGpuBackend:
    """GPU backend: proxies over HTTP to an already running llama.cpp-server.

    Implements the `Backend` protocol (`jbr_inference/serving/backends/base.py`): the
    router knows only this interface, never llama.cpp directly.
    """

    name = "gpu"

    def __init__(
        self,
        config: GpuBackendConfig | None = None,
        *,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self._config = config or GpuBackendConfig.from_env()
        self._client = httpx.Client(
            base_url=self._config.base_url,
            timeout=self._config.request_timeout_s,
            transport=transport,
        )

    def health(self) -> bool:
        """True if the server answers on `/v1/models`; never raises."""
        try:
            resp = self._client.get("/v1/models")
        except httpx.HTTPError:
            return False
        return resp.status_code == 200

    def available_models(self) -> list[str]:
        """Models actually served by THIS server (real introspection)."""
        try:
            resp = self._client.get("/v1/models")
            resp.raise_for_status()
        except httpx.HTTPError as exc:
            raise BackendUnavailableError(
                f"llama.cpp-server unreachable at {self._config.base_url}: {exc}"
            ) from exc
        return [item["id"] for item in resp.json().get("data", [])]

    def generate(
        self, *, model: str, messages: list[dict[str, str]], **params: Any
    ) -> dict[str, Any]:
        """Real `POST /v1/chat/completions`: turns any network failure into
        `BackendUnavailableError` (the router maps it to a clear 503, never
        a bare 500; see the complementary defence in depth
        in `jbr_inference/serving/app.py`).

        V1 contract: blocking path, strictly unchanged; called iff
        `stream` is absent or `False`.
        """
        payload: dict[str, Any] = {"model": model, "messages": messages}
        if params.get("temperature") is not None:
            payload["temperature"] = params["temperature"]
        if params.get("max_tokens") is not None:
            payload["max_tokens"] = params["max_tokens"]
        try:
            resp = self._client.post("/v1/chat/completions", json=payload)
            resp.raise_for_status()
        except httpx.HTTPError as exc:
            raise BackendUnavailableError(
                f"llama.cpp-server unreachable or errored at {self._config.base_url}: {exc}"
            ) from exc
        data = resp.json()
        message = data["choices"][0]["message"]
        return {"role": message.get("role", "assistant"), "content": message["content"]}

    def generate_stream(
        self, *, model: str, messages: list[dict[str, str]], **params: Any
    ) -> Iterator[str]:
        """Relay SSE streaming from the llama.cpp-server (natively OpenAI-compatible).

        Opens a streamed connection (`httpx.stream`) with `stream: true` in
        the payload; the server emits SSE `data: {...}` lines, from which we extract
        `choices[0].delta.content` and yield chunk by chunk without buffering.

        `data: [DONE]`: natural stop of the generator (the router adds `[DONE]`
        on the SSE client side).

        Any `httpx.HTTPError` or network failure mid-stream becomes a `BackendUnavailableError`.
        """
        payload: dict[str, Any] = {"model": model, "messages": messages, "stream": True}
        if params.get("temperature") is not None:
            payload["temperature"] = params["temperature"]
        if params.get("max_tokens") is not None:
            payload["max_tokens"] = params["max_tokens"]
        try:
            with self._client.stream("POST", "/v1/chat/completions", json=payload) as response:
                try:
                    response.raise_for_status()
                except httpx.HTTPStatusError as exc:
                    raise BackendUnavailableError(
                        f"llama.cpp-server HTTP error {exc.response.status_code} at "
                        f"{self._config.base_url}: {exc}"
                    ) from exc
                for line in response.iter_lines():
                    if not line.startswith("data: "):
                        continue
                    data_str = line[len("data: ") :]
                    if data_str.strip() == "[DONE]":
                        return
                    try:
                        chunk = json.loads(data_str)
                    except json.JSONDecodeError:
                        # Malformed line: ignore it (defensive, does not break the stream).
                        continue
                    content = chunk.get("choices", [{}])[0].get("delta", {}).get("content")
                    if content:
                        yield content
        except httpx.HTTPError as exc:
            raise BackendUnavailableError(
                f"llama.cpp-server stream error at {self._config.base_url}: {exc}"
            ) from exc

    def run(self, *, model: str, task: str, payload: dict[str, Any]) -> dict[str, Any]:
        """The GPU backend serves only `chat` (see `jbr_inference/models/registry.toml`); the
        router already rejects any other `task` before reaching this point
        (`task_not_supported`, 400). Defensive raise if ever invoked."""
        raise NotImplementedError(
            f"LlamaCppGpuBackend only serves task 'chat' via generate() (got task={task!r})"
        )
