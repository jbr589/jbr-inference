# SERVING-SERVICE — systemd service for the jbr-inference serving layer

Runbook for the `jbr-inference-serving.service` service (systemd **`--user`**) that
serves the OpenAI-compatible API of jbr-inference on `http://127.0.0.1:8000`.

The unit lives **outside the repository**, under `~/.config/systemd/user/`, and is
**documented** only here. **The repository carries nothing but this runbook** — no
`*.service` file is committed. In the examples below, the checkout is
assumed to be under `~/jbr-inference` (`%h/jbr-inference` in the unit, where `%h` is the
home directory resolved by systemd): adapt that path to your
installation.

---

## 1. Guard posture — loopback-bind V1

The serving layer listens on **`127.0.0.1:8000`** — never `0.0.0.0`, never a LAN
IP, never a public interface. This choice is not an implementation
detail: it is the **main safeguard of V1**. The reason:

- **No authentication in V1.** Every `/v1/*` route is freely
  accessible; `/admin/*` is mounted only if
  `JBR_INFERENCE_ENABLE_ADMIN=1` and protected by a fail-closed `Origin` guard
  (`jbr_inference/serving/origin_guard.py`), but this guard does not replace
  network authentication. Exposing the service on `0.0.0.0` without auth =
  any machine on the LAN can run inference, download and activate
  models.
- **Dev/personal use, single machine.** Unlike a simple read-only UI, the serving layer runs models, handles downloads, drives
  GPU backends. The loopback guarantees that only the machine hosting the service
  can reach it.
- **The way forward is auth ≠ bind.** When authentication becomes
  available (V-next), the bind can be opened up by deliberate decision; until
  then, `127.0.0.1` is the invariant, documented and non-negotiable.

Port `8000` is configurable through the `JBR_PORT` environment variable
(default `8000` if absent, see §2 "unit variants"). It is hard-coded
**nowhere in the application code** — always passed as a uvicorn argument
in the unit.

---

## 2. Templates (machine-local files, outside the repository)

The file below is a **template to create by hand**, once, under
`~/.config/systemd/user/`. It is **committed nowhere** in this repository.

### Variant A — read-only (without admin — chat/models only)

`~/.config/systemd/user/jbr-inference-serving.service`

```ini
[Unit]
Description=jbr-inference serving — API OpenAI-compatible loopback 127.0.0.1:8000 (read-only)
After=default.target

[Service]
Type=simple
WorkingDirectory=%h/jbr-inference
Environment=PATH=%h/jbr-inference/.venv/bin:%h/.local/bin:/usr/local/bin:/usr/bin:/bin
ExecStart=%h/jbr-inference/.venv/bin/uvicorn jbr_inference.serving.app:app --host 127.0.0.1 --port 8000
Restart=on-failure
RestartSec=5

[Install]
WantedBy=default.target
```

In this variant, **`JBR_INFERENCE_ENABLE_ADMIN` is not set**: the
`create_app()` factory does not mount the `/admin/*` router (default
behaviour — read-only). Only the public routes are available:
`GET /v1/models`, `POST /v1/chat/completions`, `POST /v1/anonymize`.

### Variant B — drivable (with admin — download/switch from a local web client)

`~/.config/systemd/user/jbr-inference-serving.service`

```ini
[Unit]
Description=jbr-inference serving — API OpenAI-compatible loopback 127.0.0.1:8000 (admin enabled)
After=default.target

[Service]
Type=simple
WorkingDirectory=%h/jbr-inference
Environment=PATH=%h/jbr-inference/.venv/bin:%h/.local/bin:/usr/local/bin:/usr/bin:/bin
Environment=JBR_INFERENCE_ENABLE_ADMIN=1
ExecStart=%h/jbr-inference/.venv/bin/uvicorn jbr_inference.serving.app:app --host 127.0.0.1 --port 8000
Restart=on-failure
RestartSec=5

[Install]
WantedBy=default.target
```

In this variant, `JBR_INFERENCE_ENABLE_ADMIN=1` is set **in the unit**
(not in the shell, not in `.env`, not in the code): the factory mounts the
`/admin/*` router, which exposes download and GPU switch.

**Why `JBR_INFERENCE_ENABLE_ADMIN=1` is acceptable here.** The deciding
point is the **bind**: an administration service listening on `0.0.0.0`
would be reachable from any machine on the LAN, and any machine on the
local network could trigger arbitrary execution.

- `jbr-inference-serving.service` listens on `127.0.0.1` exclusively. A
  LAN client **never** reaches this port: the network bind is the main
  safeguard. The fail-closed `Origin` guard (`jbr_inference/serving/origin_guard.py`),
  checked before any I/O on `/admin/*`, is a **defence in depth**:
  it also closes the scenarios where a malicious local script would send
  an admin request without going through the browser. But the first line of
  defence — the loopback bind — is structurally narrower than any HTTP
  guard.

  → **Admin is only reachable from the browser on the host.**
  This is the expected use: a local web interface (served on loopback on
  the host, on any port) drives the serving layer. No LAN client can
  trigger a download or a switch.

In production (a permanent service, with no interactive use in parallel),
**start with variant A** (read-only). Move to variant B
only when a local interface has to drive the serving layer (download/switch).

**To change variant:** edit the unit, add or remove the line
`Environment=JBR_INFERENCE_ENABLE_ADMIN=1`, then `daemon-reload` + `restart`
(§3). No other service needs restarting — the serving layer is independent.

---

## 3. Activation

Once the file has been created under `~/.config/systemd/user/`:

```bash
systemctl --user daemon-reload
systemctl --user enable --now jbr-inference-serving
```

Immediate check that the service is active:

```bash
systemctl --user status jbr-inference-serving
```

Must show `active (running)`.

---

## 4. Checks

### Service listening

```bash
# Port 8000 listening on loopback only
ss -tlnp | grep 8000
```

Must show `127.0.0.1:8000` — never `0.0.0.0:8000`.

### Working API

```bash
# List of models (OpenAI format)
curl -s http://127.0.0.1:8000/v1/models | python3 -m json.tool
```

Must return `{"object": "list", "data": [...]}` with the models of the registry
(`jbr_inference/models/registry.toml`). As long as no real GPU/NPU backend is started,
the corresponding models answer `503 backend_unavailable` to the
completion — expected behaviour, not a failure.

### Logs

```bash
# Last 40 lines (boot + any errors)
journalctl --user -u jbr-inference-serving -n 40

# Follow in real time
journalctl --user -u jbr-inference-serving -f
```

Lines expected at start-up (variant B — admin enabled):

```
INFO:     Started server process [<pid>]
INFO:     Waiting for application startup.
INFO:jbr_inference.serving.app:jbr_inference.serving.app: admin router mounted (JBR_INFERENCE_ENABLE_ADMIN=1)
INFO:     Application startup complete.
INFO:     Uvicorn running on http://127.0.0.1:8000 (Press CTRL+C to quit)
```

In variant A (read-only), the `admin router mounted` line is absent and
replaced by `admin router not mounted (JBR_INFERENCE_ENABLE_ADMIN≠1)`.

### Admin test (variant B only)

```bash
# POST /admin/models/activate — activates a GPU model (real route, needs ENABLE_ADMIN=1)
# Replace "qwen2.5-0.5b-instruct-q4km" with a model_id that exists in jbr_inference/models/registry.toml.
curl -s -X POST \
     -H "Origin: http://127.0.0.1:8000" \
     -H "Content-Type: application/json" \
     -d '{"model_id": "qwen2.5-0.5b-instruct-q4km"}' \
     http://127.0.0.1:8000/admin/models/activate | python3 -m json.tool

# Expected response if the GPU backend is active:  {"status": "ok", "model_id": "qwen2.5-0.5b-instruct-q4km"}
# Expected response if the GPU backend is not started: 404 with code "model_not_found" or "model_path_missing".

# Without a loopback Origin → 403 expected (fail-closed guard)
curl -s -X POST \
     -H "Content-Type: application/json" \
     -d '{"model_id": "qwen2.5-0.5b-instruct-q4km"}' \
     http://127.0.0.1:8000/admin/models/activate
```

---

## 5. Managing the service

### Restart after a code update

```bash
# After a git pull / git checkout in ~/jbr-inference:
systemctl --user restart jbr-inference-serving
journalctl --user -u jbr-inference-serving -n 20
```

If `pyproject.toml` or `uv.lock` has changed, resynchronise the base venv
before the restart:

```bash
cd ~/jbr-inference
uv sync
systemctl --user restart jbr-inference-serving
```

### Temporary stop

```bash
systemctl --user stop jbr-inference-serving
```

### Permanent deactivation

```bash
systemctl --user disable --now jbr-inference-serving
```

The unit stays on disk under `~/.config/systemd/user/` — it can be reactivated with
`enable --now` without recreating it.

---

## 6. Points to remember

- **`WorkingDirectory` = the repository checkout** (`%h/jbr-inference` in
  the example). `jbr_inference/serving/app.py` is imported from the project
  root — uvicorn must be launched from that directory (or the package installed
  in the venv) so that the `jbr_inference.serving.app` module resolves.
- **`Environment=PATH` puts `.venv/bin` first.** uvicorn and Python must
  come from the base venv (`.venv/`) — it is the one that holds FastAPI,
  pydantic and all the serving dependencies. Without it first in PATH,
  systemd would resolve `uvicorn` from `/usr/bin` (or find none), with a
  Python environment lacking the project's dependencies.
- **`ExecStart` points directly at the venv's uvicorn** (absolute path
  `.venv/bin/uvicorn`). No `python -m uvicorn` or `uv run uvicorn` —
  the resolved interpreter is the venv's, with no ambiguity.
- **`Type=simple`** (not `oneshot`): uvicorn is a server that runs
  continuously, not a command that terminates — `Restart=on-failure` + `RestartSec=5`
  restarts it after a crash without manual intervention.
- **`JBR_INFERENCE_ENABLE_ADMIN` in the unit, not in the shell.** The unit is
  the only source of truth for this opt-in. Setting the variable in `.bashrc`
  or a `.env` outside the unit would not work (systemd reads neither `.bashrc`
  nor the project's `.env` files — its environment is isolated).
- **Port `8000` is documented, never hard-coded in the app.** To
  change it, edit `--port 8000` on the `ExecStart` line, then `daemon-reload`
  + `restart`. Also update any client configured with this port hard-coded.
- **`JBR_INFERENCE_ENABLE_ADMIN` follows the closed vocabulary.** Only the exact
  value `"1"` enables the admin router; any other value (absent, empty, `"0"`,
  `"true"`, …) ⇒ admin not mounted + a `WARN` in the logs (principle "WARN and
  discard, never a silent cast" — see `jbr_inference/serving/app.py`,
  `_resolve_enable_admin()`). This behaviour is covered by the tests
  (`tests/`).
