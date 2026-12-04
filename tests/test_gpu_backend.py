"""Tests du backend GPU.

Hors-ligne (`not gpu`, tournent en CI) : `LlamaCppGpuBackend` exercé via
`httpx.MockTransport` (aucune dépendance réseau ni `llama_cpp`), la commande
de lancement du subprocess (pure), le routage bout-en-bout via le registre
réel, et le zéro-couplage avec `jbr_inference/backends/npu/`.

`@pytest.mark.gpu` (skippé en CI, cf. le marqueur dans `pyproject.toml`) :
un seul test qui démarre le VRAI serveur llama.cpp — nécessite d'avoir suivi
`jbr_inference/backends/gpu/README.md` (venv `.venv-gpu`, modèle téléchargé, serveur lancé
sur le port configuré) avant de lancer `uv run pytest -m gpu`.
"""

from __future__ import annotations

import ast
from pathlib import Path

import httpx
import pytest

from jbr_inference.backends.gpu.adapter import LlamaCppGpuBackend
from jbr_inference.backends.gpu.config import GpuBackendConfig
from jbr_inference.backends.gpu.server import _cuda_ld_library_path, build_launch_command
from jbr_inference.models.registry import ModelRegistry
from jbr_inference.serving.backends.base import BackendUnavailableError
from jbr_inference.serving.backends.fake import FakeBackend
from jbr_inference.serving.errors import ServingError
from jbr_inference.serving.router import Router
from jbr_inference.serving.schemas import ChatCompletionRequest, ChatMessage

GPU_MODULE_DIR = Path(__file__).parent.parent / "jbr_inference" / "backends" / "gpu"


def _config(**overrides: object) -> GpuBackendConfig:
    base = GpuBackendConfig(
        model_id="qwen2.5-7b-instruct-q4km",
        model_path="models/weights/Qwen2.5-7B-Instruct-Q4_K_M.gguf",
        model_alias="qwen2.5-7b-instruct-q4km",
        host="127.0.0.1",
        port=8081,
        n_gpu_layers=-1,
        n_ctx=4096,
        python_bin=".venv-gpu/bin/python",
        base_url="http://127.0.0.1:8081",
        request_timeout_s=5.0,
    )
    return base.__class__(**{**base.__dict__, **overrides})


# --- Config ---------------------------------------------------------------------


_JBR_GPU_ENV_VARS = (
    "JBR_GPU_MODEL_ID",
    "JBR_GPU_MODEL_PATH",
    "JBR_GPU_MODEL_ALIAS",
    "JBR_GPU_HOST",
    "JBR_GPU_PORT",
    "JBR_GPU_BASE_URL",
    "JBR_GPU_N_GPU_LAYERS",
    "JBR_GPU_N_CTX",
    "JBR_GPU_PYTHON_BIN",
    "JBR_GPU_TIMEOUT_S",
)


def test_config_from_env_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    for var in _JBR_GPU_ENV_VARS:
        monkeypatch.delenv(var, raising=False)
    config = GpuBackendConfig.from_env()
    assert config.port == 8081
    assert config.base_url == "http://127.0.0.1:8081"
    assert config.model_alias == config.model_id


def test_config_from_env_overrides(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("JBR_GPU_PORT", "9999")
    monkeypatch.setenv("JBR_GPU_HOST", "0.0.0.0")
    monkeypatch.delenv("JBR_GPU_BASE_URL", raising=False)
    config = GpuBackendConfig.from_env()
    assert config.port == 9999
    assert config.base_url == "http://0.0.0.0:9999"


# --- build_launch_command (pur) --------------------------------------------------


def test_build_launch_command_uses_config_not_hardcoded_values() -> None:
    config = _config(
        port=12345, model_path="models/weights/somewhere.gguf", n_gpu_layers=7, n_ctx=2048
    )
    cmd = build_launch_command(config)
    assert cmd[0] == config.python_bin
    assert "--port" in cmd and cmd[cmd.index("--port") + 1] == "12345"
    assert "--model" in cmd and cmd[cmd.index("--model") + 1] == "models/weights/somewhere.gguf"
    assert "--n_gpu_layers" in cmd and cmd[cmd.index("--n_gpu_layers") + 1] == "7"
    assert "--n_ctx" in cmd and cmd[cmd.index("--n_ctx") + 1] == "2048"


# --- _cuda_ld_library_path (correctif du harnais de bench) -------------------------------


def test_cuda_ld_library_path_does_not_follow_python_symlink_out_of_venv(
    tmp_path: Path,
) -> None:
    """Régression : `.venv-gpu/bin/python` est typiquement un symlink vers
    l'interpréteur système/uv. `.resolve()` le suivrait hors du venv (perdant
    le `site-packages` local où `nvidia-cuda-runtime-cu12`/`nvidia-cublas-cu12`
    sont installés) — constaté à l'usage (`LD_LIBRARY_PATH` calculé vide,
    `.resolve()` retombait sur l'interpréteur système). `.absolute()` ne doit JAMAIS suivre le
    symlink : le résultat doit rester ancré dans le venv fourni, jamais dans la
    cible du symlink."""
    venv_dir = tmp_path / ".venv-gpu"
    bin_dir = venv_dir / "bin"
    bin_dir.mkdir(parents=True)
    fake_python = bin_dir / "python"
    # symlink pointant HORS du venv, vers une cible qui n'a jamais les libs nvidia
    # (n'a même pas besoin d'exister : seule la chaîne de caractères compte, .absolute()
    # ne déréférence jamais le lien).
    outside_dir = tmp_path / "outside" / "venv"
    fake_python.symlink_to(outside_dir / "python3.12")

    nvidia_lib_dir = (
        venv_dir / "lib" / "python3.12" / "site-packages" / "nvidia" / "cuda_runtime" / "lib"
    )
    nvidia_lib_dir.mkdir(parents=True)

    config = _config(python_bin=str(fake_python))
    result = _cuda_ld_library_path(config)

    assert str(nvidia_lib_dir) in result
    assert str(outside_dir) not in result


def test_cuda_ld_library_path_discovers_python_dir_independent_of_caller_version(
    tmp_path: Path,
) -> None:
    """Le répertoire `pythonX.Y/` du venv est découvert par glob, jamais déduit
    de `sys.version_info` de l'interpréteur APPELANT — un venv `.venv-gpu` en
    Python 3.12 doit être trouvé même si ce test tourne sous un autre Python."""
    venv_dir = tmp_path / ".venv-gpu"
    bin_dir = venv_dir / "bin"
    bin_dir.mkdir(parents=True)
    fake_python = bin_dir / "python"
    fake_python.write_text("#!/bin/sh\n")  # fichier régulier, pas un symlink cette fois

    # Version délibérément improbable pour l'interpréteur qui exécute ce test.
    nvidia_lib_dir = venv_dir / "lib" / "python3.99" / "site-packages" / "nvidia" / "cublas" / "lib"
    nvidia_lib_dir.mkdir(parents=True)

    config = _config(python_bin=str(fake_python))
    result = _cuda_ld_library_path(config)

    assert str(nvidia_lib_dir) in result


def test_cuda_ld_library_path_returns_empty_string_when_no_nvidia_dir(tmp_path: Path) -> None:
    venv_dir = tmp_path / ".venv-gpu"
    (venv_dir / "bin").mkdir(parents=True)
    fake_python = venv_dir / "bin" / "python"
    fake_python.write_text("#!/bin/sh\n")

    config = _config(python_bin=str(fake_python))
    assert _cuda_ld_library_path(config) == ""


# --- LlamaCppGpuBackend, hors-ligne via httpx.MockTransport ----------------------


def test_health_true_when_server_responds_200() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"object": "list", "data": []})

    backend = LlamaCppGpuBackend(_config(), transport=httpx.MockTransport(handler))
    assert backend.health() is True


def test_health_false_when_server_unreachable() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused", request=request)

    backend = LlamaCppGpuBackend(_config(), transport=httpx.MockTransport(handler))
    assert backend.health() is False


def test_available_models_lists_server_models() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200, json={"object": "list", "data": [{"id": "qwen2.5-7b-instruct-q4km"}]}
        )

    backend = LlamaCppGpuBackend(_config(), transport=httpx.MockTransport(handler))
    assert backend.available_models() == ["qwen2.5-7b-instruct-q4km"]


def test_available_models_raises_backend_unavailable_on_network_error() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused", request=request)

    backend = LlamaCppGpuBackend(_config(), transport=httpx.MockTransport(handler))
    with pytest.raises(BackendUnavailableError):
        backend.available_models()


def test_generate_maps_real_openai_shaped_response() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/v1/chat/completions"
        return httpx.Response(
            200,
            json={
                "id": "chatcmpl-abc",
                "object": "chat.completion",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "bonjour !"},
                        "finish_reason": "stop",
                    }
                ],
            },
        )

    backend = LlamaCppGpuBackend(_config(), transport=httpx.MockTransport(handler))
    message = backend.generate(
        model="qwen2.5-7b-instruct-q4km", messages=[{"role": "user", "content": "salut"}]
    )
    assert message == {"role": "assistant", "content": "bonjour !"}


def test_generate_raises_backend_unavailable_on_raw_network_exception() -> None:
    """Une exception réseau brute (ex. `httpx.ConnectError` d'un vrai backend)
    est traduite en `BackendUnavailableError` DANS l'adaptateur (mapping
    spécifique, 503 propre) — en complément, pas en remplacement, de la
    défense en profondeur générique de `jbr_inference/serving/app.py`."""

    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused", request=request)

    backend = LlamaCppGpuBackend(_config(), transport=httpx.MockTransport(handler))
    with pytest.raises(BackendUnavailableError):
        backend.generate(
            model="qwen2.5-7b-instruct-q4km", messages=[{"role": "user", "content": "hi"}]
        )


def test_run_raises_not_implemented_gpu_only_serves_chat() -> None:
    backend = LlamaCppGpuBackend(_config())
    with pytest.raises(NotImplementedError):
        backend.run(model="qwen2.5-7b-instruct-q4km", task="anonymize", payload={})


# --- Routage bout-en-bout via le registre réel, sans toucher au routeur ---------


def test_registry_routes_gpu_model_to_gpu_backend_without_router_changes() -> None:
    """Preuve du protocole neutre : le routeur
    (`jbr_inference/serving/router.py`, inchangé par l'ajout du backend GPU) dispatche vers
    l'adaptateur GPU rien qu'en le câblant dans le dict `backends` — aucune
    ligne de `router.py` ne connaît `LlamaCppGpuBackend`."""

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "id": "chatcmpl-1",
                "object": "chat.completion",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "reponse gpu"},
                        "finish_reason": "stop",
                    }
                ],
            },
        )

    registry = ModelRegistry.load()
    gpu_backend = LlamaCppGpuBackend(_config(), transport=httpx.MockTransport(handler))
    router = Router(registry=registry, backends={"fake": FakeBackend(), "gpu": gpu_backend})

    response = router.chat(
        ChatCompletionRequest(
            model="qwen2.5-7b-instruct-q4km",
            messages=[ChatMessage(role="user", content="salut")],
        )
    )
    assert response.model == "qwen2.5-7b-instruct-q4km"
    assert response.choices[0].message.content == "reponse gpu"


def test_registry_gpu_model_returns_503_when_no_real_server_running() -> None:
    """Sans serveur réel (health() -> False), le routeur répond 503 propre —
    jamais un crash, jamais un 500 nu."""
    registry = ModelRegistry.load()
    # port 1 (tcpmux, réservé) : jamais un serveur ici — base_url doit suivre le port
    # (LlamaCppGpuBackend se connecte via `base_url`, pas `port`, cf. adapter.py).
    unreachable_backend = LlamaCppGpuBackend(_config(port=1, base_url="http://127.0.0.1:1"))
    router = Router(registry=registry, backends={"fake": FakeBackend(), "gpu": unreachable_backend})

    with pytest.raises(ServingError) as exc_info:
        router.chat(
            ChatCompletionRequest(
                model="qwen2.5-7b-instruct-q4km",
                messages=[ChatMessage(role="user", content="salut")],
            )
        )
    assert exc_info.value.status_code == 503
    assert exc_info.value.code == "backend_unavailable"


# --- Zéro couplage croisé avec jbr_inference/backends/npu/ -------------------------------------


def test_backends_gpu_never_imports_npu() -> None:
    """Vérifie statiquement qu'aucun module sous
    `jbr_inference/backends/gpu/` n'importe quoi que ce soit sous `jbr_inference/backends/npu/`."""
    py_files = sorted(GPU_MODULE_DIR.glob("*.py"))
    assert py_files, "jbr_inference/backends/gpu/ doit contenir des modules Python"
    for path in py_files:
        tree = ast.parse(path.read_text(), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert "npu" not in alias.name.split("."), (
                        f"{path}: import interdit de {alias.name!r}"
                    )
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert "npu" not in node.module.split("."), (
                    f"{path}: import interdit depuis {node.module!r}"
                )


# --- @pytest.mark.gpu : vrai serveur, requis local uniquement -------------------


@pytest.mark.gpu
def test_real_llama_cpp_server_chat_completion() -> None:
    """Exerce le VRAI llama.cpp-server (cf. jbr_inference/backends/gpu/README.md étapes 1-3
    pour le lancer avant ce test). Skippé en CI (-m "not gpu")."""
    config = GpuBackendConfig.from_env()
    backend = LlamaCppGpuBackend(config)
    assert backend.health() is True, (
        "serveur GPU indisponible — suivre jbr_inference/backends/gpu/README.md"
        " avant `pytest -m gpu`"
    )
    message = backend.generate(
        model=config.model_id,
        messages=[{"role": "user", "content": "Réponds uniquement par le mot: OK"}],
    )
    assert message["role"] == "assistant"
    assert isinstance(message["content"], str)
    assert len(message["content"].strip()) > 0
