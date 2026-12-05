"""GPU test of SSE streaming: real proof on a locally started llama.cpp-server.

Marked `@pytest.mark.gpu`: excluded from offline CI (runner without a GPU). Run locally after
starting a llama.cpp-server on the port set by `JBR_GPU_BASE_URL` (default: http://127.0.0.1:8082).

Local command (example):
  JBR_GPU_BASE_URL=http://127.0.0.1:8082 uv run pytest tests/test_streaming_gpu.py -v -m gpu

This test also serves as a starting point for the real proof captured in
`docs/bench/proofs/streaming-<date>.md`.
"""

from __future__ import annotations

import json
import time

import pytest

from jbr_inference.backends.gpu.adapter import LlamaCppGpuBackend
from jbr_inference.backends.gpu.config import GpuBackendConfig


@pytest.mark.gpu
def test_gpu_stream_yields_multiple_chunks() -> None:
    """Check that the real streaming GPU backend produces several progressive chunks.

    Proof that the tokens arrive progressively (no full buffering).
    """
    config = GpuBackendConfig.from_env()
    backend = LlamaCppGpuBackend(config=config)

    # Sanity: the server must be available.
    assert backend.health(), (
        f"llama.cpp-server not available at {config.base_url}: "
        "check that the server is running before running this test."
    )

    models = backend.available_models()
    assert models, "No model available on the GPU server"
    model_id = models[0]

    # recorded French prompt (sent to a real model, reused in a committed proof)
    messages = [{"role": "user", "content": "Compte de 1 a 5 en francais, un chiffre par ligne."}]

    chunks: list[tuple[float, str]] = []
    t0 = time.monotonic()

    gen = backend.generate_stream(model=model_id, messages=messages)
    for chunk in gen:
        t_now = time.monotonic() - t0
        chunks.append((round(t_now, 3), chunk))

    assert len(chunks) >= 3, (
        f"Expected at least 3 progressive chunks, got {len(chunks)} chunks. "
        f"Is the server perhaps buffering everything? Chunks: {chunks!r}"
    )

    # The chunks arrive at different times (not all at once).
    timestamps = [c[0] for c in chunks]
    assert timestamps[-1] > timestamps[0], "All the chunks arrive at the same instant (buffering?)."

    # Log for the manual proof.
    total = timestamps[-1]
    print(f"\n[GPU streaming proof] model={model_id}, {len(chunks)} chunks in {total:.2f}s")
    for ts, content in chunks:
        print(f"  t+{ts:.3f}s : {content!r}")


@pytest.mark.gpu
def test_gpu_stream_via_api_endpoint() -> None:
    """End-to-end test via the FastAPI API (with TestClient) on a real GPU backend.

    Checks that the `/v1/chat/completions?stream=true` route through the full app
    produces a valid SSE stream with a real GPU backend.
    """
    from fastapi.testclient import TestClient

    from jbr_inference.models.registry import ModelRegistry
    from jbr_inference.serving.app import create_app

    config = GpuBackendConfig.from_env()
    backend = LlamaCppGpuBackend(config=config)

    if not backend.health():
        pytest.skip(f"llama.cpp-server not available at {config.base_url}")

    models = backend.available_models()
    if not models:
        pytest.skip("No model available on the GPU server")
    model_id = models[0]

    # Make sure the model is in the registry, otherwise skip.
    registry = ModelRegistry.load()
    entry = registry.get(model_id)
    if entry is None:
        pytest.skip(f"Model {model_id!r} not found in the registry: add it first.")

    app = create_app(registry=registry, backends={"gpu": backend})
    client = TestClient(app, raise_server_exceptions=False)

    lines: list[str] = []
    payload = {
        "model": model_id,
        # recorded French prompt: sent to a real model and reused
        # in the committed switch proof
        "messages": [{"role": "user", "content": "Dis bonjour en une phrase courte."}],
        "stream": True,
        "max_tokens": 50,
    }
    with client.stream("POST", "/v1/chat/completions", json=payload) as resp:
        assert resp.status_code == 200
        assert "text/event-stream" in resp.headers["content-type"]
        for raw in resp.iter_lines():
            stripped = raw.strip()
            if stripped:
                lines.append(stripped)

    last = lines[-1] if lines else ""
    assert last == "data: [DONE]", f"Stream did not end cleanly: {lines[-5:]!r}"
    content_lines = [ln for ln in lines if ln.startswith("data: ") and ln != "data: [DONE]"]
    assert len(content_lines) >= 2, f"Expected at least 2 chunks, got {len(content_lines)}"

    # Validate the JSON shape of each chunk.
    for line in content_lines:
        data_str = line[len("data: ") :]
        chunk = json.loads(data_str)
        assert chunk["object"] == "chat.completion.chunk"
        assert chunk["model"] == model_id
