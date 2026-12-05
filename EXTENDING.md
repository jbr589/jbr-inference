# EXTENDING — adding a backend, adding a model

This guide starts from the real code (no imagined API): every command and every
path cited below is checked against `jbr_inference/serving/backends/base.py`,
`jbr_inference/serving/router.py`, `jbr_inference/models/registry.py` and the existing adapters in `jbr_inference/backends/gpu/`
and `jbr_inference/backends/npu/`. It complements the READMEs already in place
(`jbr_inference/serving/README.md`, `jbr_inference/backends/gpu/README.md`, `jbr_inference/backends/npu/README.md`,
`jbr_inference/models/README.md`) without duplicating them: here, the **walkthrough** — in which
order to do what, and which file to touch at each step.

## Overview: where everything lives

```
jbr_inference/serving/backends/base.py   -> the Backend protocol (neutral contract)
jbr_inference/serving/backends/fake.py   -> the reference implementation (in-memory, deterministic)
jbr_inference/serving/router.py          -> resolves model -> ModelEntry -> Backend, knows ONLY the protocol
jbr_inference/serving/app.py             -> create_app() wires the concrete backends (fake/gpu/npu)
jbr_inference/models/registry.py         -> closed vocabulary for backend/task, validated at load time
jbr_inference/models/registry.toml       -> the source of truth for model -> backend routing
jbr_inference/backends/gpu/, jbr_inference/backends/npu/ -> the real adapters, Backend protocol, zero cross-imports
```

A structural rule never to break: **`jbr_inference/serving/` never imports a
concrete backend**. It only knows `jbr_inference.serving.backends.base.Backend`
(`typing.Protocol`). Adding a backend must never require changing
a single line of `jbr_inference/serving/router.py`.

---

## Recipe 1 — Adding a backend

### Step 1 — start from `FakeBackend` as a template

`jbr_inference/serving/backends/fake.py::FakeBackend` is the reference implementation of the
protocol: in-memory, no network, deterministic. It is the safest starting point
for a new backend — copy its structure, replace the body
with your real calls.

A real backend (GPU, NPU) rather follows the **HTTP proxy** pattern of
`jbr_inference/backends/gpu/adapter.py::LlamaCppGpuBackend` or
`jbr_inference/backends/npu/adapter.py::OpenVinoNpuBackend`: the class only depends on
`httpx` (already a base dependency) and talks to a server that is already running in
its own process/venv. This is the choice that lets `jbr_inference/serving/app.py` wire
the backend by default without coupling the base venv to CUDA or OpenVINO
(see `jbr_inference/backends/gpu/README.md`, section "Integration mode chosen").

### Step 2 — implement the `Backend` protocol

The protocol is defined in `jbr_inference/serving/backends/base.py`. It has **five
methods**, of which **four are mandatory** and one is optional:

```python
class Backend(Protocol):
    def health(self) -> bool: ...

    def available_models(self) -> list[str]: ...

    def generate(
        self, *, model: str, messages: list[dict[str, str]], **params: Any
    ) -> dict[str, Any]: ...

    def generate_stream(
        self, *, model: str, messages: list[dict[str, str]], **params: Any
    ) -> Iterator[str]: ...

    def run(self, *, model: str, task: str, payload: dict[str, Any]) -> dict[str, Any]: ...
```

- **`health() -> bool`** (mandatory) — true if the backend is available.
  It must **never raise**: `jbr_inference/serving/router.py::Router.list_models()` catches
  any exception and falls back to `status="unloaded"` (see `router.py` lines
  70-77). The HTTP proxy pattern (`LlamaCppGpuBackend.health()`) catches
  `httpx.HTTPError` and returns `False`.
- **`available_models() -> list[str]`** (mandatory) — the `model_id`s that this
  backend can actually serve *right now* (real introspection, not
  the theoretical list from the registry).
- **`generate(*, model, messages, **params) -> dict`** (mandatory) — the
  blocking path of `chat`. Returns `{"role": "assistant", "content": str}`.
  V1 contract, called if and only if `stream` is absent or `False` — its shape never
  changes.
- **`run(*, model, task, payload) -> dict`** (mandatory) — non-chat
  tasks (e.g. `anonymize`). Payload and return value are opaque to the router,
  specific to the task.
- **`generate_stream(*, model, messages, **params) -> Iterator[str]`**
  (**optional**) — the SSE streaming path of `chat`, yielding raw text
  chunks. A backend that does not support it lets it raise
  `NotImplementedError` (the default Python behaviour of an unimplemented
  `Protocol` method, or an explicit implementation that raises it) —
  `jbr_inference/serving/router.py` catches this case and translates it into `BackendUnavailableError`
  (503), never a silent loss (see `router.py`
  `chat_stream_from_resolved()`, the `except NotImplementedError` block).

Any network/backend failure during a call must be translated into
`jbr_inference.serving.backends.base.BackendUnavailableError` — it is the only exception
the router knows how to map to a clean `503 backend_unavailable` (never
a bare 500). See `LlamaCppGpuBackend.generate()` for the pattern: `try/except
httpx.HTTPError` → raises `BackendUnavailableError`.

### Step 3 — wire the backend into `jbr_inference/serving/app.py`

`jbr_inference/serving/app.py::create_app()` builds the default `backends` dict:

```python
resolved_backends: dict[str, Backend] = (
    backends
    if backends is not None
    else {"fake": FakeBackend(), "gpu": LlamaCppGpuBackend(), "npu": OpenVinoNpuBackend()}
)
```

Add your backend to this dict, under the key that will also be the `backend`
value of its registry entries (step 4). The import of your module must
remain **harmless in the base venv**: if your backend has heavy
dependencies (like `optimum-intel`/`torch` for the NPU or
`llama-cpp-python` for the GPU), keep those imports **local to the functions that
need them**, never at module level in the adapter wired by default — otherwise
`uv sync` (base venv) and CI break at import time.

### Step 4 — declare the backend in the registry (closed vocabulary)

The `backend` field of a `jbr_inference/models/registry.toml` entry is a **closed
vocabulary**, validated at load time by `jbr_inference/models/registry.py`:

```python
VALID_BACKENDS = frozenset({"gpu", "npu", "fake"})
```

This is a Python constant, not a config value — adding a new
backend requires **editing this line** in `jbr_inference/models/registry.py` (and, if
the task being served is new, doing the same for `VALID_TASKS`).

Real registry behaviour if you forget this step (or in case of a
typo): `_parse_entry()` (`jbr_inference/models/registry.py`) discards the
entry from the loaded registry — the entry never appears in
`ModelRegistry.list()`/`.get()` — and emits an explicit `WARNING` on the
`jbr_inference.models.registry` logger, with the `model_id` concerned and the file
source:

```
jbr_inference.models.registry: entry discarded (backend 'my-backend' outside the closed vocabulary
['fake', 'gpu', 'npu']): model_id='...' (source=...)
```

This is **WARN and discard, never a silent cast** — the principle
applied uniformly in this repository. The behaviour is tested by
`tests/test_registry.py::test_invalid_backend_entry_is_warned_and_discarded`
(and its `task` counterpart, `test_invalid_task_entry_is_warned_and_discarded`),
on the fixture `tests/fixtures/registry_with_invalid_entry.toml` — a model
with `backend = "quantum"` (outside the table) that disappears from the loaded registry,
while leaving the valid entries intact
(`test_valid_entry_survives_alongside_invalid_ones`).

Once `VALID_BACKENDS` is updated, add a `[[models]]` entry to
`jbr_inference/models/registry.toml` with `backend = "my-backend"` and the targeted `task` —
it becomes routable immediately.

### Step 5 — zero cross-coupling, and how it is checked

A backend adapter must **never** import another backend. This is
checked *statically* (AST parsing, not just a convention) by
`tests/test_gpu_backend.py::test_backends_gpu_never_imports_npu`: the test
walks the AST of every `.py` file under `jbr_inference/backends/gpu/` and fails if an
`import`/`from ... import ...` references a module with a name segment equal to
`npu`. If you add a backend, consider a similar test for your
own directory.

### Step 6 — tests to write

Following the pattern of `tests/test_gpu_backend.py`/`tests/test_npu_backend.py`:

- The protocol in isolation (`health`, `available_models`, `generate`,
  `run`, and `generate_stream` if supported) with a mocked `httpx` transport
  (`httpx.MockTransport`, as `LlamaCppGpuBackend` and `OpenVinoNpuBackend`
  already do) — never a real network process in offline/CI tests.
- End-to-end routing through `ModelRegistry` + `Router` (like
  `test_registry_routes_gpu_model_to_gpu_backend_without_router_changes`):
  proves the router did not need to be modified.
- The `backend_unavailable` (503) case when the real server is not running.
- If the backend has a real mode that needs hardware or an external server,
  add a dedicated pytest marker in `pyproject.toml`
  (`[tool.pytest.ini_options].markers`, see the existing `gpu`/`npu`) and
  deselect it in CI (`-m "not gpu and not npu and not <your-marker>"`).

---

## Recipe 2 — Adding a model

### GPU (llama.cpp-server)

1. **Acquire the weights** (GGUF), never committed (`.gitignore`:
   `models/weights/`, `*.gguf`). Follow the pattern in
   `jbr_inference/backends/gpu/README.md` §2 (direct download, licence checked as
   ungated, `sha256sum` check documented in the README or in a
   `docs/bench/proofs/*.md`).
2. **Declare the entry** in `jbr_inference/models/registry.toml`:
   ```toml
   [[models]]
   model_id = "my-gguf-model"
   backend = "gpu"
   task = "chat"
   quant_policy = "GGUF Q4_K_M (...)"

   [models.endpoint]
   model_path = "models/weights/my-model.gguf"
   base_url = "http://127.0.0.1:8081"
   note = "..."
   ```
   `model_path` is the path resolved by `GpuLifecycleManager` for the `activate`
   admin endpoint (the `/admin/*` surface, opt-in) — if absent, the entry stays
   routable but cannot be switched through this endpoint (404
   `model_path_missing`).
3. **Real constraints**: the `llama.cpp-server` server is driven by
   `GpuBackendConfig` (`jbr_inference/backends/gpu/config.py`, env prefix `JBR_GPU_*`) —
   `model_id`/`model_path`/`host`/`port`/`n_gpu_layers`/`n_ctx` are set there,
   never hard-coded. The available VRAM bounds the model size
   and the context (`n_ctx`) — see `jbr_inference/models/README.md`, section "Quantisation
   policies", for the Q4_K_M trade-off chosen on a 12 GB RTX 3060.
4. **Test**:
   ```bash
   UV_PROJECT_ENVIRONMENT=.venv-gpu uv sync --extra gpu --python 3.12
   uv run pytest -q -m "not gpu and not npu"   # offline, httpx mocks — CI
   uv run pytest -m gpu                         # local only, real server required
   ```

### NPU (OpenVINO)

1. **Convert + quantise** the HF model to OpenVINO IR via
   `jbr_inference/backends/npu/convert_model.py` (dedicated `.venv-npu` venv, never at
   service runtime):
   ```bash
   UV_PROJECT_ENVIRONMENT=.venv-npu uv sync --extra npu --python 3.12
   .venv-npu/bin/python -m jbr_inference.backends.npu.convert_model \
     --model-id <org/hf-model> --out models/weights/<name>
   ```
2. **Real constraint: static shape mandatory.** The NPU device does not
   compile a dynamic shape — `convert_model.py` freezes
   `seq_len` at export through `model.model.reshape({"input_ids": [1, seq_len],
   "attention_mask": [1, seq_len]})` (default `DEFAULT_SEQ_LEN = 128`,
   `--seq-len` to change it). Every input is padded/truncated to that
   length *before* inference (`jbr_inference/backends/npu/inference.py`, functions
   `pad_or_truncate`/`build_attention_mask`) — never left at a
   variable size. This is not a limitation to work around: it is the
   compilation condition on `NPU` (see `docs/npu/SPIKE.md`, NPU GO verdict).
3. **Quantisation chosen: INT8 weights only**
   (`OVWeightQuantizationConfig(bits=8, sym=True)`), not weights+activations
   quantisation — the latter broke `compile_model()` with a static
   shape on OpenVINO 2026.2.1 (`jbr_inference/backends/npu/README.md` §1, details of the
   reproducible bug). If you add a model, start from that same
   scheme for as long as the upstream bug is not fixed.
4. **Declare the entry** in `jbr_inference/models/registry.toml` with `backend = "npu"`,
   `task = "anonymize"` (or a new `task` if the model serves something else
   — in which case, first add it to `VALID_TASKS` in `jbr_inference/models/registry.py`,
   same WARN-and-discard mechanism as for `backend`, see Recipe 1, step 4).
5. **Device constraint**: `NpuBackendConfig.device` (env prefix
   `JBR_NPU_*`) is also a closed vocabulary `{"NPU", "CPU"}`
   (`jbr_inference/backends/npu/config.py::VALID_DEVICES`) — any other value triggers a WARN and a
   fallback to `"NPU"` (the default), never passed through as-is to
   `openvino.Core().compile_model()`.
6. **Test** — pattern for the pure tests (no service required) in
   `tests/test_npu_backend.py`: `pad_or_truncate`, `build_attention_mask`,
   `extract_entities` (merging of adjacent entities with the same label — a known
   limitation of the NER IO schema, not a bug), then:
   ```bash
   uv run pytest -q -m "not gpu and not npu"   # offline (dummy encoder, MockTransport) — CI
   GATEWAY_IP=$(ip route show default | awk '{print $3}')
   JBR_NPU_BASE_URL="http://$GATEWAY_IP:8090" uv run pytest -m npu   # local only, real service required
   ```

---

## Checklist before merge

- [ ] The new backend implements the 4 mandatory methods of the protocol
      (+ `generate_stream` if streaming is relevant).
- [ ] `jbr_inference/serving/router.py` was not modified to add the backend (if it
      was, something leaked outside the protocol).
- [ ] `VALID_BACKENDS`/`VALID_TASKS` (`jbr_inference/models/registry.py`) updated if
      needed, with the matching `WARN and discard` test.
- [ ] No cross-import to another backend (checked by an AST test,
      see `test_backends_gpu_never_imports_npu`).
- [ ] Offline tests (mocks) pass in CI; tests marked
      `gpu`/`npu`/`<new-marker>` deselected by default.
- [ ] Importing the module wired by default in `jbr_inference/serving/app.py` remains possible
      from the base venv (no heavy dependency at module level).
