"""GPU lifecycle manager: stop→start switch of a single LLM.

Hardware constraint: 12 GB of VRAM ⇒ ONE LLM loaded at a time. This module
is the single point that owns the current llama.cpp-server `subprocess.Popen`
and the active `model_id`.

`activate(model_id)` resolves the `model_path` from the registry (the
`endpoint.model_path` field of the GPU entry), stops the current server (if it is running)
via `jbr_inference.backends.gpu.server.stop()`, then starts the new one via `server.launch()`,
reusing `_cuda_ld_library_path` + `build_launch_command` without rewriting them.

Strict PID discipline: acts ONLY on the `Popen` it holds. Never `pkill`/`pgrep`
by name: another local service may be running on the machine and must never
be killed by accident.

Typical usage (from `jbr_inference/serving/admin.py`):

    from jbr_inference.backends.gpu.lifecycle import GpuLifecycleManager
    manager = GpuLifecycleManager(config=config, registry=registry)
    manager.activate("qwen2.5-7b-instruct-q4km")
"""

from __future__ import annotations

import logging
import subprocess
import threading
from pathlib import Path

from jbr_inference.backends.gpu import server as gpu_server
from jbr_inference.backends.gpu.config import GpuBackendConfig
from jbr_inference.models.registry import ModelRegistry

logger = logging.getLogger(__name__)


class GpuLifecycleManager:
    """Owns the current llama.cpp-server subprocess and the active model_id.

    Thread-safe via an internal lock (only one activate at a time: the VRAM
    does not allow two simultaneous loads).
    """

    def __init__(
        self,
        *,
        config: GpuBackendConfig,
        registry: ModelRegistry,
    ) -> None:
        self._config = config
        self._registry = registry
        self._proc: subprocess.Popen[bytes] | None = None
        self._active_model_id: str | None = None
        self._lock = threading.Lock()

    @property
    def active_model_id(self) -> str | None:
        """Identifier of the model currently loaded (None if no server is active)."""
        return self._active_model_id

    @property
    def proc(self) -> subprocess.Popen[bytes] | None:
        """Current Popen subprocess (None if no server is active)."""
        return self._proc

    def activate(self, model_id: str) -> None:
        """Stop→start: load `model_id`, unloading any previous LLM.

        Resolves `model_path` from the registry's `endpoint.model_path` field.
        Raises `ActivateError` if `model_id` is unknown, is not a gpu backend,
        or if `endpoint.model_path` is missing from its registry entry.

        Strict PID discipline: only the internal `Popen` is stopped; never a
        `pkill` by name.
        """
        with self._lock:
            entry = self._registry.get(model_id)
            if entry is None:
                raise ActivateError(
                    f"model_id {model_id!r} is not in the registry.",
                    code="model_not_found",
                )
            if entry.backend != "gpu":
                raise ActivateError(
                    f"model_id {model_id!r} is not a gpu backend (backend={entry.backend!r}).",
                    code="not_gpu_backend",
                )
            model_path_raw: str = entry.endpoint.get("model_path", "")
            if not model_path_raw:
                raise ActivateError(
                    f"model_id {model_id!r}: endpoint.model_path field missing or empty "
                    f"in registry.toml. Cannot activate via switch.",
                    code="model_path_missing",
                )

            # Stop the current server before any new launch (a single LLM in VRAM).
            if self._proc is not None:
                logger.info(
                    "lifecycle/gpu: stopping the current server (model_id=%r, pid=%d)",
                    self._active_model_id,
                    self._proc.pid,
                )
                gpu_server.stop(self._proc)
                self._proc = None
                self._active_model_id = None

            # Build a derived config with the resolved model_path and the model_alias
            # matching the requested model_id.
            model_path = _resolve_model_path(model_path_raw)
            derived_config = _derive_config(self._config, model_id=model_id, model_path=model_path)

            logger.info(
                "lifecycle/gpu: launching the server (model_id=%r, model_path=%r)",
                model_id,
                model_path,
            )
            proc = gpu_server.launch(derived_config)
            self._proc = proc
            self._active_model_id = model_id
            logger.info(
                "lifecycle/gpu: server launched (model_id=%r, pid=%d)",
                model_id,
                proc.pid,
            )

    def deactivate(self, model_id: str) -> None:
        """Unload the GPU model and free the VRAM, without loading another one.

        Validates `model_id` against the registry (raises `ActivateError` if unknown or
        backend≠gpu), then stops the current subprocess if it is running.

        Idempotent: if no model is loaded (or if a different model is
        loaded but `model_id` is valid), the stop is still performed;
        no error is ever raised when there is nothing to unload.

        Strict PID discipline: only the internal `Popen` is stopped; never a
        `pkill` by name.
        """
        with self._lock:
            entry = self._registry.get(model_id)
            if entry is None:
                raise ActivateError(
                    f"model_id {model_id!r} is not in the registry.",
                    code="model_not_found",
                )
            if entry.backend != "gpu":
                raise ActivateError(
                    f"model_id {model_id!r} is not a gpu backend (backend={entry.backend!r}).",
                    code="not_gpu_backend",
                )
            # Idempotent: stop the owned process, if there is one.
            if self._proc is not None:
                logger.info(
                    "lifecycle/gpu: deactivation (model_id=%r, pid=%d)",
                    self._active_model_id,
                    self._proc.pid,
                )
                gpu_server.stop(self._proc)
                self._proc = None
                self._active_model_id = None
            else:
                logger.info(
                    "lifecycle/gpu: deactivate: no active server (model_id=%r), no-op.",
                    model_id,
                )

    def stop_current(self) -> None:
        """Stop the current server if it is running (strict PID, never pkill)."""
        with self._lock:
            if self._proc is not None:
                logger.info(
                    "lifecycle/gpu: explicit stop (model_id=%r, pid=%d)",
                    self._active_model_id,
                    self._proc.pid,
                )
                gpu_server.stop(self._proc)
                self._proc = None
                self._active_model_id = None


class ActivateError(Exception):
    """Semantic activation error (unknown model, non-gpu backend,
    missing model_path). Carried by the admin router to build a typed 404."""

    def __init__(self, message: str, *, code: str) -> None:
        super().__init__(message)
        self.code = code


# ---------------------------------------------------------------------------
# Private helpers
# ---------------------------------------------------------------------------


def _resolve_model_path(raw: str) -> str:
    """Resolve the model path to an absolute one if necessary.

    `model_path` is stored in registry.toml as a path relative to the repo
    root (e.g. "models/weights/Qwen2.5-7B-Instruct-Q4_K_M.gguf"). It is resolved to
    absolute from the current directory at call time; serving is
    normally started from the repo root.
    """
    p = Path(raw)
    if not p.is_absolute():
        p = Path.cwd() / p
    return str(p)


def _derive_config(
    base: GpuBackendConfig,
    *,
    model_id: str,
    model_path: str,
) -> GpuBackendConfig:
    """Build a derived config with model_id and model_path substituted.

    All the other fields (host, port, n_gpu_layers, n_ctx, python_bin, …)
    are inherited from the `base` resolved from the env variables.
    """
    return GpuBackendConfig(
        model_id=model_id,
        model_path=model_path,
        model_alias=model_id,
        host=base.host,
        port=base.port,
        n_gpu_layers=base.n_gpu_layers,
        n_ctx=base.n_ctx,
        python_bin=base.python_bin,
        base_url=base.base_url,
        request_timeout_s=base.request_timeout_s,
    )
