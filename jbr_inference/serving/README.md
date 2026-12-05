# jbr_inference/serving/ — common contract (OpenAI-compatible API + router + fake backend)

Skeleton that **all** backends depend on (GPU, NPU) — the keystone of the
project.

- `app.py` — FastAPI ASGI factory (`create_app()`), wires the router onto the
  OpenAI-compatible API. `app` (module-level) = the real instance
  (`uvicorn jbr_inference.serving.app:app`).
- `schemas.py` — pydantic schemas of the requests/responses.
- `router.py` — resolves `model` -> registry entry (`jbr_inference/models/registry.py`)
  -> backend, dispatches, translates errors (never a bare 500). Knows
  only the `Backend` protocol — never a concrete backend.
- `errors.py` — `ServingError` (envelope close to the OpenAI error format)
  + the 3 documented errors: unknown model (404 `model_not_found`), incompatible
  task (400 `task_not_supported`), unavailable backend
  (503 `backend_unavailable`).
- `jbr_inference/serving/backends/base.py` — `Backend` protocol (`typing.Protocol`) that GPU/NPU/
  fake each implement, without ever importing one another.
- `jbr_inference/serving/backends/fake.py` — deterministic in-memory backend, active in tests and CI;
  `set_available(False)` simulates unavailability.

## API

- `GET /v1/models` — lists the registry's valid models (OpenAI format
  `{"object": "list", "data": [{"id", "object": "model", "owned_by"}]}` —
  `owned_by` here carries the backend that serves the model, a documented deviation).
- `POST /v1/chat/completions` — chat (OpenAI shape: `model`, `messages[]` as
  input; `choices[0].message`, `usage` as output). Routed to the backend of the
  requested model.
- `POST /v1/anonymize` — dedicated endpoint (outside the OpenAI schema) for
  the NER/anonymisation encoder task of the NPU backend:
  `{model, text}` -> `{model, entities: [{text, label, start, end}], anonymized_text}`.

## Errors

Every failure returns an envelope `{"error": {"message", "type", "code"}}`
and an explicit HTTP status — never a bare 500:

| case                                   | status | `code`               |
|----------------------------------------|--------|-----------------------|
| model absent from the registry               | 404    | `model_not_found`     |
| model registered for another task  | 400    | `task_not_supported`  |
| backend not wired or `health()` false    | 503    | `backend_unavailable` |

## Backends wired by default

`create_app()` with no argument wires `{"fake": FakeBackend(), "gpu": ..., "npu": ...}`
(the GPU/NPU adapters are simple HTTP proxies). The default registry's
`backend = "gpu"` / `"npu"` models remain **routable** (visible
in `/v1/models`) but answer 503 `backend_unavailable` as long as no real server
is started behind the adapter — expected behaviour of the contract, not an
outage.

## Deploying as a durable service

To install the serving as a **`--user`** systemd service (loopback
`127.0.0.1:8000`, admin opt-in via `JBR_INFERENCE_ENABLE_ADMIN=1`):

→ **[../../docs/SERVING-SERVICE.md](../../docs/SERVING-SERVICE.md)**
