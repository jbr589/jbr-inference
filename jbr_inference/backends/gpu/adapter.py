"""Adaptateur backend GPU — implémente le protocole `Backend`.

Mode d'intégration RETENU : **proxy HTTP**, jamais l'embarquement direct de
`llama_cpp`. `LlamaCppGpuBackend` ne dépend que de `httpx` (déjà une dépendance
de base du projet) et proxifie chaque appel vers un llama.cpp-server (via
`llama-cpp-python[server]`, cf. `jbr_inference/backends/gpu/server.py`) déjà lancé en
subprocess séparé, dans le venv dédié `.venv-gpu`. Conséquence structurelle :
cette classe s'importe sans erreur depuis le venv de BASE (celui de `jbr_inference.serving`,
de la CI) — elle n'a jamais besoin de `llama_cpp` ni de CUDA au moment de
l'import, seulement au moment d'un appel réseau réel. C'est ce qui permet à
`jbr_inference/serving/app.py` de câbler ce backend par défaut sans coupler le venv de base
à CUDA : hors ligne (CI, pas de serveur GPU démarré), `health()` renvoie
`False` et le routeur répond 503 `backend_unavailable` — jamais une erreur
d'import, jamais un couplage venv.

`generate_stream` :
- Ouvre une connexion SSE streamée (`httpx.stream`) vers le llama.cpp-server
  avec `stream: true` (celui-ci émet nativement du SSE OpenAI-compat).
- Relay chunk par chunk sans bufferiser : chaque `data: {...}` line est parsée,
  le `delta.content` en est extrait et yielded au routeur.
- `data: [DONE]` marque la fin : le générateur s'arrête proprement.
- Toute `httpx.HTTPError` → `BackendUnavailableError` (panne réseau mid-stream
  incluse).

Zéro couplage croisé : ce module n'importe et n'importera jamais rien sous
`jbr_inference/backends/npu/` (vérifié par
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
    """Backend GPU — proxifie en HTTP vers un llama.cpp-server déjà lancé.

    Implémente le protocole `Backend` (`jbr_inference/serving/backends/base.py`) : le
    routeur ne connaît que cette interface, jamais llama.cpp directement.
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
        """True si le serveur répond sur `/v1/models` — jamais ne lève."""
        try:
            resp = self._client.get("/v1/models")
        except httpx.HTTPError:
            return False
        return resp.status_code == 200

    def available_models(self) -> list[str]:
        """Modèles effectivement servis par CE serveur (introspection réelle)."""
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
        """`POST /v1/chat/completions` réel — traduit toute panne réseau en
        `BackendUnavailableError` (le routeur la mappe en 503 clair, jamais
        un 500 nu — cf. la défense en profondeur
        complémentaire côté `jbr_inference/serving/app.py`).

        Contrat V1 : voie bloquante, strictement inchangée — appelée ssi
        `stream` est absent ou `False`.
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
        """Relay SSE streaming depuis le llama.cpp-server (OpenAI-compat natif).

        Ouvre une connexion streamée (`httpx.stream`) avec `stream: true` dans
        le payload — le serveur émet des `data: {...}` SSE lignes ; on extrait
        `choices[0].delta.content` et on yield chunk par chunk sans bufferiser.

        `data: [DONE]` : stop naturel du générateur (le routeur ajoute `[DONE]`
        côté client SSE).

        Toute `httpx.HTTPError` ou panne réseau mid-stream → `BackendUnavailableError`.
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
                        # Ligne malformée : on l'ignore (defensive, ne casse pas le flux).
                        continue
                    content = chunk.get("choices", [{}])[0].get("delta", {}).get("content")
                    if content:
                        yield content
        except httpx.HTTPError as exc:
            raise BackendUnavailableError(
                f"llama.cpp-server stream error at {self._config.base_url}: {exc}"
            ) from exc

    def run(self, *, model: str, task: str, payload: dict[str, Any]) -> dict[str, Any]:
        """Le backend GPU ne sert que `chat` (cf. `jbr_inference/models/registry.toml`) — le
        routeur écarte déjà tout autre `task` avant d'atteindre ce point
        (`task_not_supported`, 400). Levée défensive si jamais invoqué."""
        raise NotImplementedError(
            f"LlamaCppGpuBackend only serves task 'chat' via generate() (got task={task!r})"
        )
