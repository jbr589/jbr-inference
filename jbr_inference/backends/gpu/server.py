"""Lancement du llama.cpp-server (CUDA) en subprocess managé.

Le serveur réel tourne dans le venv dédié `.venv-gpu` (`llama-cpp-python[server]`,
jamais installé dans le venv de base — cf. `pyproject.toml`). Ce
module construit la commande de lancement (`build_launch_command`, pur et
testable hors-ligne) et un mince wrapper `launch()`/`stop()` autour de
`subprocess.Popen` pour l'exécution effective.

Usage typique (runbook, cf. `jbr_inference/backends/gpu/README.md`) :

    from jbr_inference.backends.gpu.config import GpuBackendConfig
    from jbr_inference.backends.gpu.server import launch, stop

    config = GpuBackendConfig.from_env()
    proc = launch(config)
    ...
    stop(proc)

Les bibliothèques CUDA (cudart/cublas) prébuild par wheel (pip, hors toolchain
système — cf. README) doivent être visibles au chargement du subprocess :
`launch()` complète `LD_LIBRARY_PATH` avec les répertoires `nvidia/*/lib` du
venv `.venv-gpu` avant de lancer la commande (cf. `_cuda_ld_library_path`).
"""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

from jbr_inference.backends.gpu.config import GpuBackendConfig


def build_launch_command(config: GpuBackendConfig) -> list[str]:
    """Commande `argv` pour lancer `llama-cpp-python[server]` avec offload CUDA.

    Pure (aucune I/O, aucun subprocess) — testable hors-ligne. Chemins,
    port, alias et paramètres GPU proviennent tous de `config` (jamais en
    dur ici).
    """
    return [
        config.python_bin,
        "-m",
        "llama_cpp.server",
        "--model",
        config.model_path,
        "--model_alias",
        config.model_alias,
        "--host",
        config.host,
        "--port",
        str(config.port),
        "--n_gpu_layers",
        str(config.n_gpu_layers),
        "--n_ctx",
        str(config.n_ctx),
    ]


def _cuda_ld_library_path(config: GpuBackendConfig) -> str:
    """Répertoires des libs CUDA (cudart/cublas) livrées par wheel pip dans le
    venv du backend GPU (`nvidia-cuda-runtime-cu12`, `nvidia-cublas-cu12` —
    cf. `jbr_inference/backends/gpu/README.md`), à préfixer à `LD_LIBRARY_PATH` pour que le
    binding CUDA prébuild de `llama-cpp-python` trouve `libcudart.so.12` /
    `libcublas.so.12` sans toolchain CUDA système installée.

    Dérivé de `config.python_bin` (chemin vers l'interpréteur du venv dédié)
    plutôt que d'un chemin en dur — reste correct si `.venv-gpu` est déplacé
    ou renommé via `JBR_GPU_PYTHON_BIN`.

    Correctif : `.venv-gpu/bin/python` est typiquement un
    **symlink** vers l'interpréteur système/uv — `Path.resolve()` le suivrait
    hors du venv (ex. `/usr` ou le store `uv python`), perdant le
    `site-packages` local où les wheels `nvidia-*` sont installés. Seul
    `.absolute()` est utilisé ici (normalise `.`/`..`, ne suit JAMAIS un
    symlink). Le répertoire `pythonX.Y/` est découvert par glob plutôt que
    déduit de `sys.version_info` de l'interpréteur APPELANT (ce module peut
    être importé depuis le venv de base, dont la version Python peut différer
    de celle de `.venv-gpu` — constaté à l'usage : appelant 3.14 vs venv
    GPU 3.12, `LD_LIBRARY_PATH` calculé vide dans les deux cas).
    """
    venv_root = Path(config.python_bin).absolute().parent.parent
    lib_dir = venv_root / "lib"
    if not lib_dir.is_dir():
        return ""
    nvidia_roots = sorted(lib_dir.glob("python3.*/site-packages/nvidia"))
    if not nvidia_roots:
        return ""
    lib_dirs = sorted(p for p in nvidia_roots[0].glob("*/lib") if p.is_dir())
    return ":".join(str(p) for p in lib_dirs)


def launch(config: GpuBackendConfig) -> subprocess.Popen[bytes]:
    """Lance le serveur en subprocess managé (ne bloque pas — le process
    tourne en arrière-plan jusqu'à `stop()` ou un arrêt externe).

    Le process hérite l'environnement courant, complété par le
    `LD_LIBRARY_PATH` CUDA (cf. `_cuda_ld_library_path`).
    """
    env = dict(os.environ)
    cuda_libs = _cuda_ld_library_path(config)
    if cuda_libs:
        existing = env.get("LD_LIBRARY_PATH", "")
        env["LD_LIBRARY_PATH"] = f"{cuda_libs}:{existing}" if existing else cuda_libs
    return subprocess.Popen(build_launch_command(config), env=env)


def stop(proc: subprocess.Popen[bytes], *, timeout_s: float = 15.0) -> None:
    """Arrêt propre (SIGTERM puis attente) du subprocess lancé par `launch()`.

    Discipline PID stricte : n'agit QUE sur le `Popen` fourni (jamais un
    `pkill`/`pgrep` large sur le nom du process).
    """
    proc.terminate()
    try:
        proc.wait(timeout=timeout_s)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait(timeout=timeout_s)
