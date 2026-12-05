# Proof — POST /admin/models/deactivate — 2026-07-23

The recorded outputs, model replies included, are reproduced verbatim.

## Context

Proof of the V-next feature `POST /admin/models/deactivate`:
unload the active GPU model without loading another one, freeing the VRAM.

## Why the end-to-end proof is deferred

At the time of the capture:

- The user's active serving: `127.0.0.1:8000` (PID 2097053) — **must not be touched**.
- Active llama.cpp: `127.0.0.1:8081` (PID 2132405) — **must not be touched**.
- VRAM used: **7381 MiB / 12288 MiB** (RTX 3060, a single LLM in VRAM).
- Starting a 2nd proof serving on `:8010` would load a 2nd GGUF → likely memory
  overrun → crash of the user's serving. Outside the authorised scope.

The end-to-end proof (activate → `/v1/models` loaded → deactivate → unloaded + nvidia-smi)
will be captured during the next maintenance window with no active serving.

## Offline proof (mocked subprocess — 100% reproducible in CI)

### Command

```
uv run pytest -q -m "not gpu and not npu" -v \
  tests/test_management.py::TestDeactivateManager \
  tests/test_management.py::TestDeactivateEndpoint
```

### Result

```
platform linux -- Python 3.14.4, pytest-9.1.1, pluggy-1.6.0
rootdir: <repo>
configfile: pyproject.toml
plugins: anyio-4.14.2
collected 10 items

tests/test_management.py::TestDeactivateManager::test_deactivate_unknown_model_raises_activate_error PASSED
tests/test_management.py::TestDeactivateManager::test_deactivate_non_gpu_backend_raises_activate_error PASSED
tests/test_management.py::TestDeactivateManager::test_deactivate_loaded_model_stops_process PASSED
tests/test_management.py::TestDeactivateManager::test_deactivate_when_nothing_loaded_is_idempotent PASSED
tests/test_management.py::TestDeactivateEndpoint::test_deactivate_unknown_model_returns_404_model_not_found PASSED
tests/test_management.py::TestDeactivateEndpoint::test_deactivate_non_gpu_model_returns_404_not_gpu_backend PASSED
tests/test_management.py::TestDeactivateEndpoint::test_deactivate_no_origin_returns_403 PASSED
tests/test_management.py::TestDeactivateEndpoint::test_deactivate_loaded_model_returns_200_unloaded PASSED
tests/test_management.py::TestDeactivateEndpoint::test_deactivate_when_nothing_loaded_returns_200_idempotent PASSED
tests/test_management.py::TestDeactivateEndpoint::test_deactivate_not_mounted_without_enable_admin PASSED

10 passed, 1 warning in 0.25s
```

### Full suite (non-regression)

```
uv run pytest -q -m "not gpu and not npu"
185 passed, 5 deselected, 1 warning in 3.78s
```

## What the tests prove

| Scenario | Test | Expected result |
|---|---|---|
| `model_id` unknown to the registry | `test_deactivate_unknown_model_returns_404_model_not_found` | 404 `model_not_found` |
| backend≠gpu | `test_deactivate_non_gpu_model_returns_404_not_gpu_backend` | 404 `not_gpu_backend` |
| No Origin header | `test_deactivate_no_origin_returns_403` | 403 `origin_not_allowed` |
| Model loaded → mocked stop | `test_deactivate_loaded_model_returns_200_unloaded` | 200 `{"status":"unloaded","model_id":...}` |
| Nothing loaded → idempotent | `test_deactivate_when_nothing_loaded_returns_200_idempotent` | 200 `{"status":"unloaded","model_id":...}` |
| Admin not mounted (opt-in absent) | `test_deactivate_not_mounted_without_enable_admin` | 404 (route does not exist) |
| Manager: model loaded → process stopped | `test_deactivate_loaded_model_stops_process` | `gpu_server.stop()` called, state reset to None |
| Manager: nothing loaded → no-op | `test_deactivate_when_nothing_loaded_is_idempotent` | `gpu_server.stop()` not called |

## PID discipline

`GpuLifecycleManager.deactivate()` calls `gpu_server.stop(self._proc)` on the only
internal `Popen` it holds. No `pkill`/`pgrep` by name. PID 2097053 (the user's
serving) and PID 2132405 (active llama.cpp) were not touched.

## VRAM at the time of the capture

```
NVIDIA GeForce RTX 3060
  memory.used  : 7381 MiB
  memory.free  : 4728 MiB  
  memory.total : 12288 MiB
```

The model loaded by the user is still present — no GPU process was
stopped during this capture.
