# TROUBLESHOOTING

Common symptoms, grouped by area, each with a verifiable diagnosis
and the actual solution applied in this repository. Only what is
backed by the code or by documentation already in place (READMEs, `docs/SERVING-SERVICE.md`,
`docs/npu/SPIKE.md`) goes in here — no guesswork.

## Contents

- [Venv / dependencies](#venv--dependencies)
- [GPU (CUDA / llama.cpp-server)](#gpu-cuda--llamacpp-server)
- [NPU (OpenVINO)](#npu-openvino)
- [Serving / API](#serving--api)
- [Ports in use / bind](#ports-in-use--bind)

---

## Venv / dependencies

### `ModuleNotFoundError: No module named 'llama_cpp'` (or `openvino`, `optimum`, `torch`) when starting the serving layer

**Diagnosis.** The base venv (`.venv/`, `uv sync` without an extra) deliberately contains
**no** GPU (CUDA) or NPU (OpenVINO) dependency — see
`pyproject.toml`, "Base dependencies" comment. `jbr_inference/serving/app.py` wires `LlamaCppGpuBackend()` and
`OpenVinoNpuBackend()` by default, but these two classes only
depend on `httpx` (already a base dependency): they import
without error even without CUDA/OpenVINO installed. If you get this error,
it means another point in the code imports `llama_cpp` or
`openvino`/`optimum` directly at module level (e.g. you started
`jbr_inference/backends/npu/convert_model.py` or `jbr_inference/backends/npu/server.py` from the
wrong venv).

**Solution.** Check which venv is active and run the right command in
the right venv:

| Module run | Venv required | Creation command |
|---|---|---|
| `uvicorn jbr_inference.serving.app:app` | `.venv` (base) | `uv sync` |
| `jbr_inference.backends.gpu.server` (real llama.cpp-server launch) | `.venv-gpu` | `UV_PROJECT_ENVIRONMENT=.venv-gpu uv sync --extra gpu --python 3.12` |
| `jbr_inference.backends.npu.convert_model` | `.venv-npu` | `UV_PROJECT_ENVIRONMENT=.venv-npu uv sync --extra npu --python 3.12` |
| `jbr_inference.backends.npu.server` in CPU dry-run on WSL | `.venv-npu` | same as above |

Never run `uv sync --extra all` to serve a real backend — it is
reserved for cross-cutting lint/typecheck (one extra = one dedicated venv, never mixed; see the
comments on the extras in `pyproject.toml`).

### `uv sync` seems to ignore `--extra gpu`/`--extra npu` or overwrites `.venv/`

**Diagnosis.** `-p`/`--python` selects the **interpreter**, never the path of
the venv. Without `UV_PROJECT_ENVIRONMENT`, `uv sync --extra gpu` installs
the GPU extra into `.venv/` (the base venv), instead of creating `.venv-gpu/` —
a mix forbidden by the separate-venvs discipline (a pitfall already hit once;
see `jbr_inference/backends/gpu/README.md` §1).

**Solution.** Always set `UV_PROJECT_ENVIRONMENT` explicitly for an
extra:

```bash
UV_PROJECT_ENVIRONMENT=.venv-gpu uv sync --extra gpu --python 3.12
UV_PROJECT_ENVIRONMENT=.venv-npu uv sync --extra npu --python 3.12
```

### `uv sync --extra npu` refuses to resolve `transformers`

**Diagnosis.** `transformers` 5 floor and upstream cap, not a usage error. The
`[npu]` extra requires `transformers>=5.10,<6`: the floor covers the published
advisories and stays clear of the `transformers==5.0.0` regression that breaks
the conversion of the CamemBERT SentencePiece tokenizer (`TypeError: argument
'vocab': 'str' object cannot be converted to 'PyTuple'`, fixed in 5.5.0). The
real upper bound comes from `optimum-intel` itself (2.3.0 declares
`transformers<5.16`), so a resolution error usually means an older
`optimum-intel` (or a stale lock) is in play.

**Solution.** Use the locked versions (`uv sync --locked --extra npu`). If you
have to relax the lock, keep `optimum-intel[openvino]>=2.3` and re-run the whole
chain (export + quantisation + compile + inference) before trusting the result:
see the comment above the `transformers` dependency in `pyproject.toml`.

### `AutoTokenizer.from_pretrained` fails during `convert_model.py`

**Diagnosis.** `sentencepiece` and/or `protobuf` is missing from the
`.venv-npu` venv — these packages are required to extract the SentencePiece
vocabulary of the CamemBERT tokenizer but are not direct dependencies
of `optimum-intel`.

**Solution.** They are already listed in the `[npu]` extra of `pyproject.toml`
(`sentencepiece>=0.2`, `protobuf>=5.28`) — check that `uv sync --extra npu`
was re-run after a recent pull, and that `.venv-npu` really is the
active one (`which python` must point to it).

---

## GPU (CUDA / llama.cpp-server)

### The `llama.cpp-server` server crashes at start-up with a CUDA library loading error (`libcudart.so.12`, `libcublas.so.12` not found)

**Diagnosis.** The prebuilt wheel `llama-cpp-python[server]==0.3.34`
(installed through the third-party index `llama-cpp-python-cu125`) does **not bundle**
the CUDA runtime libraries — it expects to find them through a system CUDA toolkit
or `LD_LIBRARY_PATH`. On a machine without a native CUDA toolkit (only
`libcuda.so.1`, the WSL driver, present under `/usr/lib/wsl/lib/`), loading
fails.

**Solution.** Install the missing libs as pip wheels (no
compilation, just `.so` files) directly into `.venv-gpu`:

```bash
.venv-gpu/bin/pip install nvidia-cuda-runtime-cu12 nvidia-cublas-cu12
```

If you start the server through `jbr_inference.backends.gpu.server.launch()`, `LD_LIBRARY_PATH`
is completed automatically with the venv's `nvidia/*/lib` directories
(`_cuda_ld_library_path`, `jbr_inference/backends/gpu/server.py`) — no manual
step needed *after* the installation above. If you run the
`python -m llama_cpp.server` command by hand (without going through `launch()`),
you have to export `LD_LIBRARY_PATH` yourself (see the full command in
`jbr_inference/backends/gpu/README.md` §3).

### `health()` of the GPU backend always returns `False` / `chat` requests on a GPU model answer `503 backend_unavailable`

**Diagnosis.** This is the **expected** behaviour, not a failure, as long as
the `llama.cpp-server` server has not been started separately (`jbr_inference/serving/app.py`
wires `LlamaCppGpuBackend()` by default, but it only proxies
over HTTP — it starts nothing itself). `Router._resolve()`
(`jbr_inference/serving/router.py`) checks `backend.health()` before dispatching and raises
`backend_unavailable` (503) if the server is not reachable.

**Solution.** Start the real GPU server (`jbr_inference/backends/gpu/README.md` §3) before
calling `/v1/chat/completions` on a `backend = "gpu"` model. In CI and
offline, this 503 is the correct behaviour — the offline tests
use the `fake` backend, never a real one.

---

## NPU (OpenVINO)

### `compile_model()` fails with `RuntimeError: Check 'convert->constant_fold(...)' failed`

**Diagnosis.** A known bug in OpenVINO **2026.2.1** with static
weights+activations quantisation (`OVQuantizationConfig`, SmoothQuant) on a
model reshaped to a static shape — reproducible, independent of the
reshape/quantise order (`jbr_inference/backends/npu/README.md` §1).

**Solution.** `jbr_inference/backends/npu/convert_model.py` already uses
**weights-only** quantisation (`OVWeightQuantizationConfig(bits=8, sym=True)`), which
compiles and runs inference correctly with a static shape — verified on CPU and NPU. Do not
go back to `OVQuantizationConfig` until a future OpenVINO release
has fixed this bug.

### The NPU model answers correctly for short inputs but truncates/rejects long ones

**Diagnosis.** The NPU model is exported with a **static shape**
(`seq_len=128` by default, `jbr_inference/backends/npu/convert_model.py`) — the NPU device
does not compile a dynamic shape. Any input longer than `seq_len`
is **truncated**, any shorter input is **padded** — this is not a
bug, it is the documented compilation constraint (`docs/npu/SPIKE.md`, NPU GO
verdict).

**Solution.** There is no way around it without reconverting the model with a
larger `seq_len` (`--seq-len` of `convert_model.py`) — beware, this
increases compilation time and NPU memory. If the use case requires
highly variable sequences, consider chunking upstream rather than an
oversized `seq_len`.

### The NPU service (native Windows) starts but silently falls back to CPU

**Diagnosis.** This is **not** the behaviour of the code: an exception on
`compile_model(model, "NPU")` (device absent, driver broken) is written to
`server.err.log`, with no silent fallback to CPU (`docs/npu/SPIKE.md` §3,
`jbr_inference/backends/npu/README.md` §2.3). If you observe a silent fallback, it is
because `JBR_NPU_DEVICE` was explicitly set to `"CPU"` — check the
process's environment variable, not the default behaviour.

**Solution.** Check `server.err.log` on the Windows side for an exception on
`compile_model`. Also check the value of `JBR_NPU_DEVICE`: it is a closed
vocabulary `{"NPU", "CPU"}` (`jbr_inference/backends/npu/config.py::VALID_DEVICES`)
— any value outside the table (a typo such as lowercase `"npu"`, `"GPU"`, ...) triggers a
`WARNING` and a fallback to the default `"NPU"` (never silent, never
passed through as-is to OpenVINO):

```
jbr_inference.backends.npu.config: JBR_NPU_DEVICE='...' outside the closed vocabulary
['CPU', 'NPU'] — falling back to 'NPU'
```

### The WSL client cannot reach the NPU service on `localhost`/`127.0.0.1`

**Diagnosis.** Confirmed WSL2 NAT behaviour: `localhost`/`127.0.0.1`
are **unreachable** from WSL towards a native Windows service. The service
must be started with `JBR_NPU_HOST=0.0.0.0` on the Windows side, and the WSL client
must resolve the default gateway IP **dynamically** (reassigned
by WSL's internal DHCP, never hard-coded).

**Solution.**

```bash
GATEWAY_IP=$(ip route show default | awk '{print $3}')   # or jbr_inference.backends.npu.config.resolve_wsl_gateway_ip()
curl -s http://$GATEWAY_IP:8090/health
JBR_NPU_BASE_URL="http://$GATEWAY_IP:8090" uv run uvicorn jbr_inference.serving.app:app --host 127.0.0.1 --port 8000
```

See `jbr_inference/backends/npu/README.md` §3 for the full details.

---

## Serving / API

### All `/admin/*` requests return `403 origin_not_allowed`

**Diagnosis.** The Origin guard (`jbr_inference/serving/origin_guard.py`) is
**fail-closed**: a request without an `Origin` header, or with a
non-loopback `Origin`, is systematically rejected — even locally, a `curl` without
`-H "Origin: ..."` fails by design.

**Solution.** Add the loopback `Origin` header explicitly:

```bash
curl -s -X POST -H "Origin: http://127.0.0.1:8000" -H "Content-Type: application/json" \
  -d '{"model_id": "..."}' http://127.0.0.1:8000/admin/models/activate
```

Also check that the admin router is actually mounted:
`JBR_INFERENCE_ENABLE_ADMIN` must be exactly `"1"` (closed
vocabulary) — see the next entry.

### The admin router does not mount although `JBR_INFERENCE_ENABLE_ADMIN` seems to be set

**Diagnosis.** `_resolve_enable_admin()` (`jbr_inference/serving/app.py`) accepts
**only one exact value**: `"1"`. Any other value — absent, empty,
`"0"`, `"true"`, `"True"`, `"yes"` — is treated as `False`, with an
explicit `WARNING` if the value is non-empty and different from `"1"`:

```
JBR_INFERENCE_ENABLE_ADMIN='true' is outside the closed vocabulary (only "1" enables
admin) — admin router NOT mounted.
```

**Solution.** Set `JBR_INFERENCE_ENABLE_ADMIN=1` (the digit `1`, not the
word `true`). If started through systemd, the variable must be on the unit
(`Environment=JBR_INFERENCE_ENABLE_ADMIN=1`), never in `.bashrc` or a
project `.env` (systemd does not read them) — see `docs/SERVING-SERVICE.md`
§6.

### A `chat/completions` request returns `500 internal_error` instead of an expected code

**Diagnosis.** `jbr_inference/serving/app.py` has a catch-all handler
(`_unhandled_exception_handler`) that guarantees no exception leaves
the app without the `{"error": {...}}` envelope — but a `500 internal_error`
signals that the exception was **not** an anticipated `ServingError`
(`model_not_found`/`task_not_supported`/`backend_unavailable`). It is a
defence-in-depth signal, not a nominal case: a backend raised a raw
exception (e.g. `httpx.ConnectError`) instead of translating it into
`BackendUnavailableError`.

**Solution.** If the error comes from a backend you are developing, check
that it translates every network failure into
`jbr_inference.serving.backends.base.BackendUnavailableError` (see EXTENDING.md, Recipe 1
step 2) rather than letting the native exception of its HTTP client leak.

---

## Ports in use / bind

### `uvicorn` refuses to start: `[Errno 98] Address already in use` on port 8000

**Diagnosis.** Another process is already listening on `127.0.0.1:8000` — often
a previous instance of the serving layer that was not stopped cleanly (strict PID
discipline expected, see `jbr_inference/backends/gpu/README.md`/`jbr_inference/backends/npu/README.md`,
section "Strict PID discipline").

**Solution.**

```bash
ss -tlnp | grep 8000
```

Identify the listening PID and stop it **by target** (`kill <PID>`) — never a broad
`pkill`/`pgrep`: this port may be shared with a durable service
(`docs/SERVING-SERVICE.md`) or coexist with other local services
(never kill a process by name). To change the serving port,
pass `--port <other>` on the `uvicorn` command (never hard-coded in the app).

### `jbr_inference.bench.runner` or a real backend seems to connect to the wrong server

**Diagnosis.** The default ports are fixed and documented — a mismatch
usually points to a forgotten environment variable or a command
copied from another context:

| Service | Default port | Config variable |
|---|---|---|
| `jbr_inference.serving.app:app` (OpenAI-compatible API) | 8000 | uvicorn's `--port` argument (no dedicated variable in the application code) |
| `llama.cpp-server` (GPU) | 8081 | `JBR_GPU_PORT`/`JBR_GPU_BASE_URL` (`jbr_inference/backends/gpu/config.py`) |
| OpenVINO service (NPU) | 8090 | `JBR_NPU_PORT`/`JBR_NPU_BASE_URL` (`jbr_inference/backends/npu/config.py`) |

**Solution.** Check `ss -tlnp | grep <port>` to confirm which process
is actually listening at that address, and cross-check with `jbr_inference/models/registry.toml`
(`[models.endpoint].base_url`), which documents the URLs expected for each entry.

### The NPU service's `0.0.0.0` bind exposes the port to the LAN

**Diagnosis.** This is an **explicit and documented** choice, not a default:
the `0.0.0.0` bind on the Windows side is needed for the WSL→Windows seam
(`localhost` unreachable under WSL2 NAT, see the NPU section above). The default
of `NpuBackendConfig` remains `127.0.0.1` (`jbr_inference/backends/npu/config.py`) — it is
the documented *launch* command that sets `JBR_NPU_HOST=0.0.0.0`
explicitly.

**Solution.** Accept the documented risk (dev/personal machine,
Windows inbound-connection prompt on first launch) or harden it by scoping a Windows
inbound-traffic rule to the WSL subnet, or by switching to the `mirrored`
network mode (`.wslconfig`) for a strict loopback bind — see
`jbr_inference/backends/npu/README.md` §2.3, security note. The serving layer itself
(`jbr_inference/serving/app.py`) remains strictly loopback `127.0.0.1` — never
`0.0.0.0` (see `docs/SERVING-SERVICE.md` §1, non-negotiable V1 safeguard).
