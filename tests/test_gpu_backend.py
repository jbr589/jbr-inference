"""Tests of the GPU backend.

Offline (`not gpu`, run in CI): `LlamaCppGpuBackend` exercised via
`httpx.MockTransport` (no network dependency nor `llama_cpp`), the subprocess
launch command (pure), end-to-end routing through the real registry,
and the zero-coupling with `jbr_inference/backends/npu/`.

`@pytest.mark.gpu` (skipped in CI, see the marker in `pyproject.toml`):
a single test that starts the REAL llama.cpp server; it requires having followed
`jbr_inference/backends/gpu/README.md` (`.venv-gpu` venv, model downloaded, server started
on the configured port) before running `uv run pytest -m gpu`.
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


# --- build_launch_command (pure) --------------------------------------------------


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


# --- _cuda_ld_library_path (bench harness fix) -------------------------------------------


def test_cuda_ld_library_path_does_not_follow_python_symlink_out_of_venv(
    tmp_path: Path,
) -> None:
    """Regression: `.venv-gpu/bin/python` is typically a symlink to the
    system/uv interpreter. `.resolve()` would follow it out of the venv (losing
    the local `site-packages` where `nvidia-cuda-runtime-cu12`/`nvidia-cublas-cu12`
    are installed); seen in practice (`LD_LIBRARY_PATH` computed empty,
    `.resolve()` fell back to the system interpreter). `.absolute()` must NEVER follow the
    symlink: the result must stay anchored in the venv provided, never in the
    symlink's target."""
    venv_dir = tmp_path / ".venv-gpu"
    bin_dir = venv_dir / "bin"
    bin_dir.mkdir(parents=True)
    fake_python = bin_dir / "python"
    # symlink pointing OUTSIDE the venv, to a target that never has the nvidia libs
    # (it does not even need to exist: only the string matters, .absolute()
    # never dereferences the link).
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
    """The venv's `pythonX.Y/` directory is discovered by glob, never deduced
    from the `sys.version_info` of the CALLING interpreter: a `.venv-gpu` venv in
    Python 3.12 must be found even if this test runs under another Python."""
    venv_dir = tmp_path / ".venv-gpu"
    bin_dir = venv_dir / "bin"
    bin_dir.mkdir(parents=True)
    fake_python = bin_dir / "python"
    fake_python.write_text("#!/bin/sh\n")  # regular file, not a symlink this time

    # Version deliberately improbable for the interpreter running this test.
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


# --- LlamaCppGpuBackend, offline via httpx.MockTransport -------------------------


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
                        "message": {"role": "assistant", "content": "hello!"},
                        "finish_reason": "stop",
                    }
                ],
            },
        )

    backend = LlamaCppGpuBackend(_config(), transport=httpx.MockTransport(handler))
    message = backend.generate(
        model="qwen2.5-7b-instruct-q4km", messages=[{"role": "user", "content": "hi"}]
    )
    assert message == {"role": "assistant", "content": "hello!"}


def test_generate_raises_backend_unavailable_on_raw_network_exception() -> None:
    """A raw network exception (e.g. `httpx.ConnectError` from a real backend)
    is translated into `BackendUnavailableError` IN the adapter (specific
    mapping, clean 503), in addition to, not in place of, the generic
    defence in depth of `jbr_inference/serving/app.py`."""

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


# --- End-to-end routing via the real registry, without touching the router -------


def test_registry_routes_gpu_model_to_gpu_backend_without_router_changes() -> None:
    """Proof of the neutral protocol: the router
    (`jbr_inference/serving/router.py`, unchanged by the addition of the GPU backend) dispatches to
    the GPU adapter merely by wiring it into the `backends` dict; no
    line of `router.py` knows `LlamaCppGpuBackend`."""

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "id": "chatcmpl-1",
                "object": "chat.completion",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "gpu response"},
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
            messages=[ChatMessage(role="user", content="hi")],
        )
    )
    assert response.model == "qwen2.5-7b-instruct-q4km"
    assert response.choices[0].message.content == "gpu response"


def test_registry_gpu_model_returns_503_when_no_real_server_running() -> None:
    """Without a real server (health() -> False), the router answers a clean 503;
    never a crash, never a bare 500."""
    registry = ModelRegistry.load()
    # port 1 (tcpmux, reserved): never a server here; base_url must follow the port
    # (LlamaCppGpuBackend connects via `base_url`, not `port`, see adapter.py).
    unreachable_backend = LlamaCppGpuBackend(_config(port=1, base_url="http://127.0.0.1:1"))
    router = Router(registry=registry, backends={"fake": FakeBackend(), "gpu": unreachable_backend})

    with pytest.raises(ServingError) as exc_info:
        router.chat(
            ChatCompletionRequest(
                model="qwen2.5-7b-instruct-q4km",
                messages=[ChatMessage(role="user", content="hi")],
            )
        )
    assert exc_info.value.status_code == 503
    assert exc_info.value.code == "backend_unavailable"


# --- Zero cross-coupling with jbr_inference/backends/npu/ --------------------------------------


def test_backends_gpu_never_imports_npu() -> None:
    """Statically checks that no module under `jbr_inference/backends/gpu/` imports anything under
    `jbr_inference/backends/npu/`."""
    py_files = sorted(GPU_MODULE_DIR.glob("*.py"))
    assert py_files, "jbr_inference/backends/gpu/ must contain Python modules"
    for path in py_files:
        tree = ast.parse(path.read_text(), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert "npu" not in alias.name.split("."), (
                        f"{path}: forbidden import of {alias.name!r}"
                    )
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert "npu" not in node.module.split("."), (
                    f"{path}: forbidden import from {node.module!r}"
                )


# --- @pytest.mark.gpu: real server, required locally only -----------------------


@pytest.mark.gpu
def test_real_llama_cpp_server_chat_completion() -> None:
    """Exercises the REAL llama.cpp-server (see jbr_inference/backends/gpu/README.md steps 1-3
    to start it before this test). Skipped in CI (-m "not gpu")."""
    config = GpuBackendConfig.from_env()
    backend = LlamaCppGpuBackend(config)
    assert backend.health() is True, (
        "GPU server unavailable: follow jbr_inference/backends/gpu/README.md before `pytest -m gpu`"
    )
    message = backend.generate(
        model=config.model_id,
        # recorded French prompt (sent to a real model, reused in a committed proof)
        messages=[{"role": "user", "content": "Réponds uniquement par le mot: OK"}],
    )
    assert message["role"] == "assistant"
    assert isinstance(message["content"], str)
    assert len(message["content"].strip()) > 0
