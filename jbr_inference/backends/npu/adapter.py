"""Adaptateur backend NPU — implémente le protocole `Backend`.

Patron IDENTIQUE à `jbr_inference/backends/gpu/adapter.py` : mode d'intégration **proxy HTTP**,
jamais
l'embarquement direct d'`openvino`/`tokenizers`. `OpenVinoNpuBackend` ne dépend que de
`httpx` (déjà une dépendance de BASE du projet) — elle s'importe donc sans erreur dans le
venv de base (celui de `jbr_inference.serving`, de la CI), qui n'a jamais OpenVINO. Le service réel
(`jbr_inference/backends/npu/server.py`) tourne dans un process séparé (Windows natif aujourd'hui,
lancé via l'interop `powershell.exe`/`cmd.exe` — cf. `jbr_inference/backends/npu/README.md`), jamais
embarqué dans ce process. `jbr_inference/serving/app.py` câble `OpenVinoNpuBackend()` par défaut :
hors-ligne (CI, pas de service NPU démarré), `health()` renvoie `False` (connexion
refusée) → le routeur répond 503 `backend_unavailable`, jamais une erreur d'import ni un
crash au démarrage de l'app.

Zéro couplage croisé : ce module n'importe et n'importera jamais rien sous
`jbr_inference/backends/gpu/` (vérifié par
`tests/test_npu_backend.py::test_backends_npu_never_imports_gpu`, symétrique du test
inverse `tests/test_gpu_backend.py::test_backends_gpu_never_imports_npu`).
"""

from __future__ import annotations

from typing import Any

import httpx

from jbr_inference.backends.npu.config import NpuBackendConfig
from jbr_inference.serving.backends.base import BackendUnavailableError


class OpenVinoNpuBackend:
    """Backend NPU — proxifie en HTTP vers `jbr_inference/backends/npu/server.py` déjà lancé.

    Implémente le protocole `Backend` (`jbr_inference/serving/backends/base.py`) : le routeur ne
    connaît que cette interface, jamais OpenVINO directement. Ne sert QUE la tâche
    `anonymize` via `run()` — `generate()` lève `NotImplementedError` (symétrique de
    `LlamaCppGpuBackend.run()` pour la tâche `chat`, cf. `jbr_inference/models/registry.toml`).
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
        """True si le service NPU répond 200 sur `/health` — jamais ne lève."""
        try:
            resp = self._client.get("/health")
        except httpx.HTTPError:
            return False
        return resp.status_code == 200

    def available_models(self) -> list[str]:
        """Modèle effectivement servi par CE service (introspection réelle via
        `/health`, pas une valeur en dur — le service n'en sert qu'un seul à la fois)."""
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
        """Le backend NPU ne sert que `anonymize` via `run()` (cf.
        `jbr_inference/models/registry.toml`) — le routeur écarte déjà tout autre `task` avant
        d'atteindre ce point (`task_not_supported`, 400). Levée défensive si jamais
        invoqué directement."""
        raise NotImplementedError(
            f"OpenVinoNpuBackend only serves task 'anonymize' via run() (got model={model!r})"
        )

    def run(self, *, model: str, task: str, payload: dict[str, Any]) -> dict[str, Any]:
        """`POST /anonymize` réel — traduit toute panne réseau en
        `BackendUnavailableError` (le routeur la mappe en 503 clair, jamais un 500 nu —
        même défense en profondeur que le backend GPU)."""
        try:
            resp = self._client.post("/anonymize", json={"text": payload["text"]})
            resp.raise_for_status()
        except httpx.HTTPError as exc:
            raise BackendUnavailableError(
                f"NPU service unreachable or errored at {self._config.base_url}: {exc}"
            ) from exc
        data = resp.json()
        return {"entities": data["entities"], "anonymized_text": data["anonymized_text"]}
