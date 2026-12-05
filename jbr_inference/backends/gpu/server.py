"""Launching the llama.cpp-server (CUDA) as a managed subprocess.

The real server runs in the dedicated `.venv-gpu` venv (`llama-cpp-python[server]`,
never installed in the base venv; see `pyproject.toml`). This
module builds the launch command (`build_launch_command`, pure and
testable offline) and a thin `launch()`/`stop()` wrapper around
`subprocess.Popen` for the actual execution.

Typical usage (runbook, see `jbr_inference/backends/gpu/README.md`):

    from jbr_inference.backends.gpu.config import GpuBackendConfig
    from jbr_inference.backends.gpu.server import launch, stop

    config = GpuBackendConfig.from_env()
    proc = launch(config)
    ...
    stop(proc)

The prebuilt CUDA libraries (cudart/cublas) shipped as wheels (pip, outside the
system toolchain; see the README) must be visible when the subprocess loads:
`launch()` extends `LD_LIBRARY_PATH` with the `nvidia/*/lib` directories of the
`.venv-gpu` venv before running the command (see `_cuda_ld_library_path`).
"""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

from jbr_inference.backends.gpu.config import GpuBackendConfig


def build_launch_command(config: GpuBackendConfig) -> list[str]:
    """`argv` command to launch `llama-cpp-python[server]` with CUDA offload.

    Pure (no I/O, no subprocess) and testable offline. Paths,
    port, alias and GPU parameters all come from `config` (never hard-coded
    here).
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
    """Directories of the CUDA libs (cudart/cublas) shipped as pip wheels in the
    GPU backend's venv (`nvidia-cuda-runtime-cu12`, `nvidia-cublas-cu12`;
    see `jbr_inference/backends/gpu/README.md`), to be prepended to `LD_LIBRARY_PATH` so that the
    prebuilt CUDA binding of `llama-cpp-python` finds `libcudart.so.12` /
    `libcublas.so.12` without a system CUDA toolchain installed.

    Derived from `config.python_bin` (path to the dedicated venv's interpreter)
    rather than from a hard-coded path: stays correct if `.venv-gpu` is moved
    or renamed via `JBR_GPU_PYTHON_BIN`.

    Fix: `.venv-gpu/bin/python` is typically a
    **symlink** to the system/uv interpreter; `Path.resolve()` would follow it
    out of the venv (e.g. `/usr` or the `uv python` store), losing the local
    `site-packages` where the `nvidia-*` wheels are installed. Only
    `.absolute()` is used here (normalises `.`/`..`, NEVER follows a
    symlink). The `pythonX.Y/` directory is discovered by glob rather than
    deduced from the `sys.version_info` of the CALLING interpreter (this module may
    be imported from the base venv, whose Python version may differ
    from that of `.venv-gpu`; seen in practice: caller 3.14 vs GPU venv
    3.12, `LD_LIBRARY_PATH` computed empty in both cases).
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
    """Launch the server as a managed subprocess (does not block: the process
    runs in the background until `stop()` or an external stop).

    The process inherits the current environment, extended with the CUDA
    `LD_LIBRARY_PATH` (see `_cuda_ld_library_path`).
    """
    env = dict(os.environ)
    cuda_libs = _cuda_ld_library_path(config)
    if cuda_libs:
        existing = env.get("LD_LIBRARY_PATH", "")
        env["LD_LIBRARY_PATH"] = f"{cuda_libs}:{existing}" if existing else cuda_libs
    return subprocess.Popen(build_launch_command(config), env=env)


def stop(proc: subprocess.Popen[bytes], *, timeout_s: float = 15.0) -> None:
    """Clean stop (SIGTERM then wait) of the subprocess started by `launch()`.

    Strict PID discipline: acts ONLY on the `Popen` provided (never a broad
    `pkill`/`pgrep` on the process name).
    """
    proc.terminate()
    try:
        proc.wait(timeout=timeout_s)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait(timeout=timeout_s)
