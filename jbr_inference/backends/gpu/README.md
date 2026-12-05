# jbr_inference/backends/gpu/ — llama.cpp-server (CUDA) behind the common API

GPU backend adapter: serves the `qwen2.5-7b-instruct-q4km` model
(registry `jbr_inference/models/registry.toml`) through a CUDA llama.cpp-server, proxied over
HTTP by `LlamaCppGpuBackend` (`adapter.py`) — the `Backend` protocol
(`jbr_inference/serving/backends/base.py`), nothing else.

## Integration mode chosen: HTTP proxy to a server managed as a subprocess

Two possible options: a **proxy** to an external server,
or direct **embedding** of `llama_cpp` in the adapter. Choice made:
**proxy**. Reasons:

- `LlamaCppGpuBackend` (`adapter.py`) depends only on `httpx` (already a
  BASE dependency of the project) — so it imports without error in the
  base venv (that of `jbr_inference/serving/`, and of CI), which never has CUDA. Direct
  embedding (`import llama_cpp` in the adapter) would have forced us either
  to install CUDA in the base venv (which would violate the
  separate-venvs discipline), or to do a fragile conditional import.
- The server (`llama-cpp-python[server]`, `[gpu]` extra) runs in the dedicated
  `.venv-gpu` venv, started as a **separate process** — consistent with the
  "one venv per backend, never mixed" discipline.
- `jbr_inference/serving/app.py` wires `LlamaCppGpuBackend()` by default: offline (CI,
  no GPU server started), `health()` returns `False` (connection
  refused) → the router answers 503 `backend_unavailable`, never an import
  error nor a crash when the app starts.

## Installation route chosen: prebuilt CUDA wheel (no local CUDA toolchain)

`llama-cpp-python[server]` provides a CUDA binding + its own OpenAI-compatible
server (`python -m llama_cpp.server`, endpoints `/v1/chat/completions`,
`/v1/models`...). A prebuilt-wheel index (GitHub Pages of the
`abetlen/llama-cpp-python` project) avoids compiling from source (no
`nvcc`/CUDA toolchain installed on this machine — verified: `which nvcc` →
nothing). Pinned in `pyproject.toml`:

```toml
[project.optional-dependencies]
gpu = ["llama-cpp-python[server]==0.3.34"]

[[tool.uv.index]]
name = "llama-cpp-python-cu125"
url = "https://abetlen.github.io/llama-cpp-python/whl/cu125"
explicit = true   # consulted ONLY for llama-cpp-python — never by the base/CI `uv sync`

[tool.uv.sources]
llama-cpp-python = { index = "llama-cpp-python-cu125" }
```

`cu125` = the most recent CUDA version published by this index to date;
forward-compatible with the Windows driver 596.36 (CUDA runtime 13.2 reported
by `nvidia-smi`).

**Known pitfall**: this prebuilt wheel does NOT bundle the
CUDA runtime libraries (`libcudart.so.12`, `libcublas.so.12`) — it
loads them dynamically, expecting to find them on the system (natively installed CUDA
toolkit) or in `LD_LIBRARY_PATH`. This machine has no system CUDA
toolkit (only `libcuda.so.1`, the WSL driver, is present via
`/usr/lib/wsl/lib/`). Fix: install the missing libs as **pip
wheels** (they ship only the `.so` files, no compilation) directly in
`.venv-gpu`:

```bash
.venv-gpu/bin/pip install nvidia-cuda-runtime-cu12 nvidia-cublas-cu12
```

`jbr_inference/backends/gpu/server.py::launch()` automatically completes `LD_LIBRARY_PATH`
with the venv's `nvidia/*/lib` directories when launching the subprocess —
no manual step is required after the installation above.

## 1. Create the dedicated venv + install the GPU deps

```bash
cd /path/to/jbr-inference   # root of your checkout
UV_PROJECT_ENVIRONMENT=.venv-gpu uv sync --extra gpu --python 3.12
.venv-gpu/bin/pip install nvidia-cuda-runtime-cu12 nvidia-cublas-cu12
```

(`UV_PROJECT_ENVIRONMENT` drives the venv path — `-p`/`--python` chooses
the interpreter, not the path; one extra = one dedicated venv, see the comments on the extras in `pyproject.toml`.)

## 2. Acquire the model (weights NOT committed — gitignored)

Model chosen: **Qwen2.5-7B-Instruct**, **GGUF Q4_K_M** quantisation
(~4.4 GB), published by `bartowski/Qwen2.5-7B-Instruct-GGUF` on Hugging Face —
**Apache-2.0 licence, public access without authentication** (verified by
direct download). Replaces the initial placeholder
`llama-3.1-8b-instruct-q4km`: Llama 3.1 is **gated** on Hugging Face
(requires an account + licence acceptance + token), incompatible with a
simple `curl` download runbook. Qwen2.5-7B-Instruct is a drop-in replacement
of the same size class (7-8B instruct) and the same quantisation policy.

```bash
mkdir -p models/weights
curl -L -C - -o models/weights/Qwen2.5-7B-Instruct-Q4_K_M.gguf \
  "https://huggingface.co/bartowski/Qwen2.5-7B-Instruct-GGUF/resolve/main/Qwen2.5-7B-Instruct-Q4_K_M.gguf"
```

Expected size: 4,683,074,240 bytes. `-C -` allows resuming after an
interruption (rerun the same command). Checksum of the copy used for the
real-execution proof (`docs/bench/proofs/gpu-2026-07-21.md`):

```
sha256:65b8fcd92af6b4fefa935c625d1ac27ea29dcb6ee14589c55a8f115ceaaa1423
```

## 3. Start the server

Configuration through `JBR_GPU_*` environment variables (never hard-coded — see
`jbr_inference/backends/gpu/config.py`); defaults already aligned with `jbr_inference/models/registry.toml`
(port **8081**, dedicated — does not collide with a generic use of 8080).

```bash
cd /path/to/jbr-inference   # root of your checkout
python3 -c "
from jbr_inference.backends.gpu.config import GpuBackendConfig
from jbr_inference.backends.gpu.server import launch
proc = launch(GpuBackendConfig.from_env())
print('PID:', proc.pid)
"
```

(or directly, the manual equivalent — `launch()` adds `LD_LIBRARY_PATH`
for you, so if you do not go through it, export it by hand):

```bash
CUDART_DIR=".venv-gpu/lib/python3.12/site-packages/nvidia/cuda_runtime/lib"
CUBLAS_DIR=".venv-gpu/lib/python3.12/site-packages/nvidia/cublas/lib"
LD_LIBRARY_PATH="$CUDART_DIR:$CUBLAS_DIR:$LD_LIBRARY_PATH" \
  .venv-gpu/bin/python -m llama_cpp.server \
  --model models/weights/Qwen2.5-7B-Instruct-Q4_K_M.gguf \
  --model_alias qwen2.5-7b-instruct-q4km \
  --host 127.0.0.1 --port 8081 \
  --n_gpu_layers -1 --n_ctx 4096
```

Wait for `INFO: Uvicorn running on http://127.0.0.1:8081` before testing.
**Strict PID discipline**: note the PID displayed, stop ONLY that process
(`kill <PID>`, or `jbr_inference.backends.gpu.server.stop(proc)` if started via `launch()`) —
never a broad `pkill`/`pgrep` (so as not to kill other services on the
machine).

## 4. Check / consume through the common API

Once the server is running, `uvicorn jbr_inference.serving.app:app` (BASE venv, not
`.venv-gpu` — the adapter depends only on `httpx`) routes
`chat/completions` on `qwen2.5-7b-instruct-q4km` to this server:

```bash
curl -s http://127.0.0.1:8081/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model": "qwen2.5-7b-instruct-q4km", "messages": [{"role": "user", "content": "..."}]}'
```

## 5. Tests

```bash
uv run pytest -q -m "not gpu and not npu"   # offline (httpx.MockTransport mocks) — CI
uv run pytest -m gpu                         # local ONLY, real server required (step 3)
```

## 6. Clean stop + restart (for example for the bench)

```bash
kill <PID noted in step 3>
```

To restart later (e.g. NPU vs GPU bench): repeat step 3
as is (the model is already downloaded, the venv already ready — only
the server launch step needs redoing).
