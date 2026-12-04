# Preuve — POST /admin/models/deactivate — 2026-07-23

## Contexte

Preuve de la feature V-next `POST /admin/models/deactivate` :
décharger le modèle GPU actif sans en charger un autre, libérant la VRAM.

## Pourquoi la preuve end-to-end est différée

Au moment de la capture :

- Serving de l'utilisateur actif : `127.0.0.1:8000` (PID 2097053) — **intouchable**.
- llama.cpp actif : `127.0.0.1:8081` (PID 2132405) — **intouchable**.
- VRAM utilisée : **7381 MiB / 12288 MiB** (RTX 3060, un seul LLM en VRAM).
- Lancer un 2e serving de preuve sur `:8010` chargerait un 2e GGUF → dépassement
  mémoire probable → crash du serving de l'utilisateur. Hors périmètre autorisé.

La preuve end-to-end (activate → `/v1/models` loaded → deactivate → unloaded + nvidia-smi)
sera capturée lors de la prochaine fenêtre de maintenance sans serving actif.

## Preuve offline (subprocess mocké — 100% reproductible en CI)

### Commande

```
uv run pytest -q -m "not gpu and not npu" -v \
  tests/test_management.py::TestDeactivateManager \
  tests/test_management.py::TestDeactivateEndpoint
```

### Résultat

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

### Suite complète (non-régression)

```
uv run pytest -q -m "not gpu and not npu"
185 passed, 5 deselected, 1 warning in 3.78s
```

## Ce que les tests prouvent

| Scénario | Test | Résultat attendu |
|---|---|---|
| `model_id` inconnu du registre | `test_deactivate_unknown_model_returns_404_model_not_found` | 404 `model_not_found` |
| backend≠gpu | `test_deactivate_non_gpu_model_returns_404_not_gpu_backend` | 404 `not_gpu_backend` |
| Sans en-tête Origin | `test_deactivate_no_origin_returns_403` | 403 `origin_not_allowed` |
| Modèle chargé → stop mocké | `test_deactivate_loaded_model_returns_200_unloaded` | 200 `{"status":"unloaded","model_id":...}` |
| Rien chargé → idempotent | `test_deactivate_when_nothing_loaded_returns_200_idempotent` | 200 `{"status":"unloaded","model_id":...}` |
| Admin non monté (opt-in absent) | `test_deactivate_not_mounted_without_enable_admin` | 404 (route inexistante) |
| Manager : modèle chargé → process arrêté | `test_deactivate_loaded_model_stops_process` | `gpu_server.stop()` appelé, état remis à None |
| Manager : rien chargé → no-op | `test_deactivate_when_nothing_loaded_is_idempotent` | `gpu_server.stop()` non appelé |

## Discipline PID

`GpuLifecycleManager.deactivate()` appelle `gpu_server.stop(self._proc)` sur le seul
`Popen` interne qu'il détient. Aucun `pkill`/`pgrep` par nom. PID 2097053 (serving
de l'utilisateur) et PID 2132405 (llama.cpp actif) n'ont pas été touchés.

## VRAM au moment de la capture

```
NVIDIA GeForce RTX 3060
  memory.used  : 7381 MiB
  memory.free  : 4728 MiB  
  memory.total : 12288 MiB
```

Le modèle chargé par l'utilisateur reste présent — aucun process GPU n'a été
arrêté pendant cette capture.
