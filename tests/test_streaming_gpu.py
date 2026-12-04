"""Test GPU du streaming SSE — preuve reelle sur un llama.cpp-server lance localement.

Marque `@pytest.mark.gpu` : exclu de la CI offline (runner sans GPU).
A lancer localement apres avoir demarre un llama.cpp-server sur le port
configure par `JBR_GPU_BASE_URL` (defaut : http://127.0.0.1:8082).

Commande locale (exemple) :
  JBR_GPU_BASE_URL=http://127.0.0.1:8082 uv run pytest tests/test_streaming_gpu.py -v -m gpu

Ce test sert egalement de point de depart pour la preuve reelle capturee dans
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
    """Verifie que le backend GPU stream reel produit plusieurs chunks progressifs.

    Preuve que les tokens arrivent progressivement (pas de bufferisation totale).
    """
    config = GpuBackendConfig.from_env()
    backend = LlamaCppGpuBackend(config=config)

    # Sanity : le serveur doit etre disponible.
    assert backend.health(), (
        f"llama.cpp-server non disponible sur {config.base_url} — "
        "verifiez que le serveur est lance avant d'executer ce test."
    )

    models = backend.available_models()
    assert models, "Aucun modele disponible sur le serveur GPU"
    model_id = models[0]

    messages = [{"role": "user", "content": "Compte de 1 a 5 en francais, un chiffre par ligne."}]

    chunks: list[tuple[float, str]] = []
    t0 = time.monotonic()

    gen = backend.generate_stream(model=model_id, messages=messages)
    for chunk in gen:
        t_now = time.monotonic() - t0
        chunks.append((round(t_now, 3), chunk))

    assert len(chunks) >= 3, (
        f"Attendu au moins 3 chunks progressifs, obtenu {len(chunks)} chunks. "
        f"Le serveur bufferise peut-etre tout ? Chunks : {chunks!r}"
    )

    # Les chunks arrivent a des moments differents (pas tous en meme temps).
    timestamps = [c[0] for c in chunks]
    assert timestamps[-1] > timestamps[0], (
        "Tous les chunks arrivent au meme instant (bufferisation ?)."
    )

    # Log pour la preuve manuelle.
    total = timestamps[-1]
    print(f"\n[GPU streaming proof] model={model_id}, {len(chunks)} chunks en {total:.2f}s")
    for ts, content in chunks:
        print(f"  t+{ts:.3f}s : {content!r}")


@pytest.mark.gpu
def test_gpu_stream_via_api_endpoint() -> None:
    """Test end-to-end via l'API FastAPI (avec TestClient) sur backend GPU reel.

    Verifie que la route `/v1/chat/completions?stream=true` via l'app complete
    produit un flux SSE valide avec un backend GPU reel.
    """
    from fastapi.testclient import TestClient

    from jbr_inference.models.registry import ModelRegistry
    from jbr_inference.serving.app import create_app

    config = GpuBackendConfig.from_env()
    backend = LlamaCppGpuBackend(config=config)

    if not backend.health():
        pytest.skip(f"llama.cpp-server non disponible sur {config.base_url}")

    models = backend.available_models()
    if not models:
        pytest.skip("Aucun modele disponible sur le serveur GPU")
    model_id = models[0]

    # On s'assure que le modele est dans le registre, sinon on skippe.
    registry = ModelRegistry.load()
    entry = registry.get(model_id)
    if entry is None:
        pytest.skip(f"Modele {model_id!r} non trouve dans le registre — ajoutez-le d'abord.")

    app = create_app(registry=registry, backends={"gpu": backend})
    client = TestClient(app, raise_server_exceptions=False)

    lines: list[str] = []
    payload = {
        "model": model_id,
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
    assert last == "data: [DONE]", f"Flux non termine proprement : {lines[-5:]!r}"
    content_lines = [ln for ln in lines if ln.startswith("data: ") and ln != "data: [DONE]"]
    assert len(content_lines) >= 2, f"Attendu au moins 2 chunks, obtenu {len(content_lines)}"

    # Valider la forme JSON de chaque chunk.
    for line in content_lines:
        data_str = line[len("data: ") :]
        chunk = json.loads(data_str)
        assert chunk["object"] == "chat.completion.chunk"
        assert chunk["model"] == model_id
