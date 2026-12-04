"""Manager de cycle de vie GPU — switch stop→start d'un seul LLM.

Contrainte matérielle : 12 Go VRAM ⇒ UN SEUL LLM chargé à la fois. Ce module
est le point unique qui possède le `subprocess.Popen` courant du llama.cpp-server
et le `model_id` actif.

`activate(model_id)` résout le `model_path` depuis le registre (champ
`endpoint.model_path` de l'entrée GPU), arrête le serveur courant (s'il tourne)
via `jbr_inference.backends.gpu.server.stop()`, puis lance le nouveau via `server.launch()` —
en réutilisant `_cuda_ld_library_path` + `build_launch_command` sans les réécrire.

Discipline PID stricte : n'agit QUE sur le `Popen` qu'il détient. Jamais de
`pkill`/`pgrep` par nom — un autre service local peut tourner sur la machine et ne doit jamais
être tué par inadvertance.

Usage typique (depuis `jbr_inference/serving/admin.py`) :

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
    """Possède le subprocess llama.cpp-server courant et le model_id actif.

    Thread-safe via un verrou interne (un seul activate à la fois — la VRAM
    ne permet pas deux chargements simultanés).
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
        """Identifiant du modèle actuellement chargé (None si aucun serveur actif)."""
        return self._active_model_id

    @property
    def proc(self) -> subprocess.Popen[bytes] | None:
        """Subprocess Popen courant (None si aucun serveur actif)."""
        return self._proc

    def activate(self, model_id: str) -> None:
        """Stop→start : charge `model_id`, déchargeant tout LLM précédent.

        Résout `model_path` depuis le champ `endpoint.model_path` du registre.
        Lève `ActivateError` si `model_id` est inconnu, n'est pas un backend gpu,
        ou si `endpoint.model_path` est absent de son entrée registre.

        Discipline PID stricte : seul le `Popen` interne est arrêté — jamais un
        `pkill` par nom.
        """
        with self._lock:
            entry = self._registry.get(model_id)
            if entry is None:
                raise ActivateError(
                    f"model_id {model_id!r} inconnu du registre.",
                    code="model_not_found",
                )
            if entry.backend != "gpu":
                raise ActivateError(
                    f"model_id {model_id!r} n'est pas un backend gpu (backend={entry.backend!r}).",
                    code="not_gpu_backend",
                )
            model_path_raw: str = entry.endpoint.get("model_path", "")
            if not model_path_raw:
                raise ActivateError(
                    f"model_id {model_id!r} : champ endpoint.model_path absent ou vide "
                    f"dans registry.toml. Impossible d'activer via switch.",
                    code="model_path_missing",
                )

            # Stop le serveur courant avant tout nouveau lancement (un seul LLM en VRAM).
            if self._proc is not None:
                logger.info(
                    "lifecycle/gpu: arrêt du serveur courant (model_id=%r, pid=%d)",
                    self._active_model_id,
                    self._proc.pid,
                )
                gpu_server.stop(self._proc)
                self._proc = None
                self._active_model_id = None

            # Construit une config dérivée avec le model_path résolu et le model_alias
            # correspondant au model_id demandé.
            model_path = _resolve_model_path(model_path_raw)
            derived_config = _derive_config(self._config, model_id=model_id, model_path=model_path)

            logger.info(
                "lifecycle/gpu: lancement du serveur (model_id=%r, model_path=%r)",
                model_id,
                model_path,
            )
            proc = gpu_server.launch(derived_config)
            self._proc = proc
            self._active_model_id = model_id
            logger.info(
                "lifecycle/gpu: serveur lancé (model_id=%r, pid=%d)",
                model_id,
                proc.pid,
            )

    def deactivate(self, model_id: str) -> None:
        """Décharge le modèle GPU et libère la VRAM, sans en charger un autre.

        Valide `model_id` contre le registre (lève `ActivateError` si inconnu ou
        backend≠gpu), puis arrête le subprocess courant s'il tourne.

        Idempotente : si aucun modèle n'est chargé (ou si un modèle différent est
        chargé mais que `model_id` est valide), l'arrêt est quand même effectué —
        on ne lève jamais d'erreur quand il n'y a rien à décharger.

        Discipline PID stricte : seul le `Popen` interne est arrêté — jamais un
        `pkill` par nom.
        """
        with self._lock:
            entry = self._registry.get(model_id)
            if entry is None:
                raise ActivateError(
                    f"model_id {model_id!r} inconnu du registre.",
                    code="model_not_found",
                )
            if entry.backend != "gpu":
                raise ActivateError(
                    f"model_id {model_id!r} n'est pas un backend gpu (backend={entry.backend!r}).",
                    code="not_gpu_backend",
                )
            # Idempotent : on arrête le process détenu, s'il existe.
            if self._proc is not None:
                logger.info(
                    "lifecycle/gpu: déactivation (model_id=%r, pid=%d)",
                    self._active_model_id,
                    self._proc.pid,
                )
                gpu_server.stop(self._proc)
                self._proc = None
                self._active_model_id = None
            else:
                logger.info(
                    "lifecycle/gpu: deactivate — aucun serveur actif (model_id=%r), no-op.",
                    model_id,
                )

    def stop_current(self) -> None:
        """Arrête le serveur courant s'il tourne (PID strict, jamais pkill)."""
        with self._lock:
            if self._proc is not None:
                logger.info(
                    "lifecycle/gpu: arrêt explicite (model_id=%r, pid=%d)",
                    self._active_model_id,
                    self._proc.pid,
                )
                gpu_server.stop(self._proc)
                self._proc = None
                self._active_model_id = None


class ActivateError(Exception):
    """Erreur sémantique de l'activation (modèle inconnu, backend non-gpu,
    model_path manquant). Portée par le router admin pour construire un 404 typé."""

    def __init__(self, message: str, *, code: str) -> None:
        super().__init__(message)
        self.code = code


# ---------------------------------------------------------------------------
# Helpers privés
# ---------------------------------------------------------------------------


def _resolve_model_path(raw: str) -> str:
    """Résout le chemin du modèle en absolu si nécessaire.

    `model_path` est stocké dans registry.toml comme chemin relatif à la racine du
    repo (ex. "models/weights/Qwen2.5-7B-Instruct-Q4_K_M.gguf"). On le résout en
    absolu à partir du répertoire courant au moment de l'appel — le serving est
    normalement lancé depuis la racine du repo.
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
    """Construit une config dérivée avec model_id et model_path substitués.

    Tous les autres champs (host, port, n_gpu_layers, n_ctx, python_bin, …)
    sont hérités du `base` résolu depuis les variables d'env.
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
