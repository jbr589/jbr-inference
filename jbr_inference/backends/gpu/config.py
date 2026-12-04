"""Configuration du backend GPU — jamais en dur.

Toute la configuration (base URL, port, chemin du modèle, paramètres GPU) se
pilote par variables d'environnement (préfixe `JBR_GPU_`), avec des valeurs
par défaut cohérentes avec `jbr_inference/models/registry.toml`. `GpuBackendConfig` est un
dataclass pur (aucune I/O au chargement, hormis la lecture de `os.environ`) —
`jbr_inference/backends/gpu/adapter.py` (le client HTTP) et `jbr_inference/backends/gpu/server.py`
(le
lanceur de subprocess) le consomment tous les deux, pour rester alignés sur
la même source de configuration.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

#: Modèle par défaut : Qwen2.5-7B-Instruct, GGUF Q4_K_M (cf. jbr_inference/backends/gpu/README.md
#: pour la justification du choix face au placeholder Llama 3.1 8B du registre initial).
_DEFAULT_MODEL_ID = "qwen2.5-7b-instruct-q4km"
_DEFAULT_MODEL_PATH = "models/weights/Qwen2.5-7B-Instruct-Q4_K_M.gguf"
_DEFAULT_HOST = "127.0.0.1"
_DEFAULT_PORT = 8081
# -1 : décharge toutes les couches sur GPU (un 7B Q4_K_M tient en 12 Go VRAM).
_DEFAULT_N_GPU_LAYERS = -1
_DEFAULT_N_CTX = 4096
_DEFAULT_TIMEOUT_S = 120.0
_DEFAULT_PYTHON_BIN = ".venv-gpu/bin/python"


@dataclass(frozen=True)
class GpuBackendConfig:
    """Configuration résolue du backend GPU (llama.cpp-server CUDA).

    - `base_url`/`request_timeout_s` : consommés par `jbr_inference/backends/gpu/adapter.py`
      (le client HTTP qui proxifie vers le serveur déjà lancé).
    - `model_path`/`model_alias`/`host`/`port`/`n_gpu_layers`/`n_ctx`/`python_bin` :
      consommés par `jbr_inference/backends/gpu/server.py` (construction de la commande de
      lancement du subprocess llama-cpp-python[server]).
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
        """Résout la config depuis l'environnement (`JBR_GPU_*`), défauts documentés."""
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
