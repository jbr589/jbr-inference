"""GPU backend configuration: never hard-coded.

All of the configuration (base URL, port, model path, GPU parameters) is
driven by environment variables (prefix `JBR_GPU_`), with default values
consistent with `jbr_inference/models/registry.toml`. `GpuBackendConfig` is a
pure dataclass (no I/O at load time, apart from reading `os.environ`);
`jbr_inference/backends/gpu/adapter.py` (the HTTP client) and `jbr_inference/backends/gpu/server.py`
(the
subprocess launcher) both consume it, so that they stay aligned on
the same configuration source.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

#: Default model: Qwen2.5-7B-Instruct, GGUF Q4_K_M (see jbr_inference/backends/gpu/README.md
#: for the reasoning behind the choice over the initial registry's Llama 3.1 8B placeholder).
_DEFAULT_MODEL_ID = "qwen2.5-7b-instruct-q4km"
_DEFAULT_MODEL_PATH = "models/weights/Qwen2.5-7B-Instruct-Q4_K_M.gguf"
_DEFAULT_HOST = "127.0.0.1"
_DEFAULT_PORT = 8081
# -1: offloads every layer to the GPU (a 7B Q4_K_M fits in 12 GB of VRAM).
_DEFAULT_N_GPU_LAYERS = -1
_DEFAULT_N_CTX = 4096
_DEFAULT_TIMEOUT_S = 120.0
_DEFAULT_PYTHON_BIN = ".venv-gpu/bin/python"


@dataclass(frozen=True)
class GpuBackendConfig:
    """Resolved configuration of the GPU backend (llama.cpp-server CUDA).

    - `base_url`/`request_timeout_s`: consumed by `jbr_inference/backends/gpu/adapter.py`
      (the HTTP client that proxies to the already running server).
    - `model_path`/`model_alias`/`host`/`port`/`n_gpu_layers`/`n_ctx`/`python_bin`:
      consumed by `jbr_inference/backends/gpu/server.py` (building the launch command
      of the llama-cpp-python[server] subprocess).
    """

    model_id: str
    model_path: str
    model_alias: str
    host: str
    port: int
    n_gpu_layers: int
    n_ctx: int
    python_bin: str
    base_url: str
    request_timeout_s: float

    @classmethod
    def from_env(cls) -> GpuBackendConfig:
        """Resolve the config from the environment (`JBR_GPU_*`), with documented defaults."""
        model_id = os.environ.get("JBR_GPU_MODEL_ID", _DEFAULT_MODEL_ID)
        host = os.environ.get("JBR_GPU_HOST", _DEFAULT_HOST)
        port = int(os.environ.get("JBR_GPU_PORT", str(_DEFAULT_PORT)))
        base_url = os.environ.get("JBR_GPU_BASE_URL", f"http://{host}:{port}")
        return cls(
            model_id=model_id,
            model_path=os.environ.get("JBR_GPU_MODEL_PATH", _DEFAULT_MODEL_PATH),
            model_alias=os.environ.get("JBR_GPU_MODEL_ALIAS", model_id),
            host=host,
            port=port,
            n_gpu_layers=int(os.environ.get("JBR_GPU_N_GPU_LAYERS", str(_DEFAULT_N_GPU_LAYERS))),
            n_ctx=int(os.environ.get("JBR_GPU_N_CTX", str(_DEFAULT_N_CTX))),
            python_bin=os.environ.get("JBR_GPU_PYTHON_BIN", _DEFAULT_PYTHON_BIN),
            base_url=base_url,
            request_timeout_s=float(os.environ.get("JBR_GPU_TIMEOUT_S", str(_DEFAULT_TIMEOUT_S))),
        )
