"""Tests du backend NPU.

Hors-ligne (`not npu`, tournent en CI, aucune dépendance à `openvino`/`tokenizers` — pas
l'extra `[npu]` installé) :
  - `jbr_inference/backends/npu/inference.py` (logique pure : padding, masque, regroupement de
  spans,
    anonymisation) exercée directement, sans modèle ni tokenizer réel ;
  - `NpuBackendConfig` (vocabulaire fermé `device`, défauts/overrides d'env) ;
  - `jbr_inference/backends/npu/server.py` : routage HTTP réel (`ThreadingHTTPServer` sur un port
    éphémère) avec un encodeur FACTICE (`NerEncoder` est un `Protocol` — un simple objet
    dupliquant l'interface suffit, aucun modèle OpenVINO requis) ;
  - `OpenVinoNpuBackend` exercé via `httpx.MockTransport` (aucune dépendance réseau) ;
  - routage bout-en-bout via le registre réel ;
  - zéro-couplage avec `jbr_inference/backends/gpu/` (AST, symétrique de
    `tests/test_gpu_backend.py::test_backends_gpu_never_imports_npu`).

`@pytest.mark.npu` (skippé en CI, cf. le marqueur dans `pyproject.toml`) : exerce
le VRAI service NPU (Windows natif ou repli CPU) — nécessite d'avoir suivi
`jbr_inference/backends/npu/README.md` (conversion du modèle, service lancé, `JBR_NPU_BASE_URL`
pointant
dessus) avant de lancer `uv run pytest -m npu`.
"""

from __future__ import annotations

import ast
import http.client
import subprocess
import threading
from http.server import ThreadingHTTPServer
from pathlib import Path

import httpx
import pytest

from jbr_inference.backends.npu.adapter import OpenVinoNpuBackend
from jbr_inference.backends.npu.config import NpuBackendConfig, resolve_wsl_gateway_ip
from jbr_inference.backends.npu.inference import (
    TokenPrediction,
    anonymize_text,
    build_attention_mask,
    extract_entities,
    pad_or_truncate,
)
from jbr_inference.backends.npu.server import _make_handler
from jbr_inference.models.registry import ModelRegistry
from jbr_inference.serving.backends.base import BackendUnavailableError
from jbr_inference.serving.backends.fake import FakeBackend
from jbr_inference.serving.errors import ServingError
from jbr_inference.serving.router import Router
from jbr_inference.serving.schemas import AnonymizeRequest

NPU_MODULE_DIR = Path(__file__).parent.parent / "jbr_inference" / "backends" / "npu"


def _config(**overrides: object) -> NpuBackendConfig:
    base = NpuBackendConfig(
        model_id="ner-anonymizer-fr-int8",
        model_dir="models/weights/ner-anonymizer-fr-int8",
        device="NPU",
        host="127.0.0.1",
        port=8090,
        seq_len=128,
        base_url="http://127.0.0.1:8090",
        request_timeout_s=5.0,
    )
    return base.__class__(**{**base.__dict__, **overrides})


# --- jbr_inference/backends/npu/inference.py (pur) ---------------------------------------------


def test_pad_or_truncate_pads_short_sequences() -> None:
    assert pad_or_truncate([1, 2, 3], seq_len=5, pad_id=0) == [1, 2, 3, 0, 0]


def test_pad_or_truncate_truncates_long_sequences() -> None:
    assert pad_or_truncate([1, 2, 3, 4, 5], seq_len=3, pad_id=0) == [1, 2, 3]


def test_pad_or_truncate_exact_length_is_noop() -> None:
    assert pad_or_truncate([1, 2], seq_len=2, pad_id=0) == [1, 2]


def test_build_attention_mask_marks_real_tokens_only() -> None:
    assert build_attention_mask(3, seq_len=5) == [1, 1, 1, 0, 0]


def test_build_attention_mask_clamps_out_of_range_length() -> None:
    assert build_attention_mask(10, seq_len=4) == [1, 1, 1, 1]
    assert build_attention_mask(-1, seq_len=4) == [0, 0, 0, 0]


def test_extract_entities_merges_consecutive_same_label_tokens() -> None:
    text = "Jean Dupont habite a Lyon"
    predictions = [
        TokenPrediction(label="O", start=0, end=0),  # <s>
        TokenPrediction(label="I-PER", start=0, end=4),  # Jean
        TokenPrediction(label="I-PER", start=5, end=11),  # Dupont
        TokenPrediction(label="O", start=12, end=18),  # habite
        TokenPrediction(label="O", start=19, end=20),  # a
        TokenPrediction(label="I-LOC", start=21, end=25),  # Lyon
        TokenPrediction(label="O", start=0, end=0),  # </s>
    ]
    entities = extract_entities(predictions, text=text)
    assert entities == [
        {"text": "Jean Dupont", "label": "I-PER", "start": 0, "end": 11},
        {"text": "Lyon", "label": "I-LOC", "start": 21, "end": 25},
    ]


def test_extract_entities_ignores_special_and_outside_tokens() -> None:
    predictions = [
        TokenPrediction(label="O", start=0, end=0),
        TokenPrediction(label="O", start=0, end=4),
        TokenPrediction(label="O", start=0, end=0),
    ]
    assert extract_entities(predictions, text="Salut") == []


def test_extract_entities_trims_leading_space_from_sentencepiece_offset() -> None:
    """Chez ce tokenizer SentencePiece (marqueur `▁`), le premier sous-mot d'un span NER
    porte un offset qui inclut l'espace précédent (ex. `(12, 24)` pour `" Jean Dupont"`,
    constaté sur le vrai modèle) — `extract_entities` doit recadrer le span
    sur le texte réel, jamais renvoyer une entité avec un espace en tête."""
    text = "Mon collegue Jean Dupont habite a Lyon."
    predictions = [
        TokenPrediction(label="I-PER", start=12, end=17),  # "▁Jean" (inclut l'espace)
        TokenPrediction(label="I-PER", start=17, end=24),  # "▁Dupont" (idem)
        TokenPrediction(label="O", start=24, end=31),
    ]
    entities = extract_entities(predictions, text=text)
    assert entities == [{"text": "Jean Dupont", "label": "I-PER", "start": 13, "end": 24}]


def test_extract_entities_splits_adjacent_different_labels() -> None:
    text = "Paris Renault"
    predictions = [
        TokenPrediction(label="I-LOC", start=0, end=5),
        TokenPrediction(label="I-ORG", start=6, end=13),
    ]
    entities = extract_entities(predictions, text=text)
    assert entities == [
        {"text": "Paris", "label": "I-LOC", "start": 0, "end": 5},
        {"text": "Renault", "label": "I-ORG", "start": 6, "end": 13},
    ]


def test_anonymize_text_replaces_spans_right_to_left() -> None:
    text = "Jean habite a Paris"
    entities = [
        {"text": "Jean", "label": "I-PER", "start": 0, "end": 4},
        {"text": "Paris", "label": "I-LOC", "start": 14, "end": 19},
    ]
    assert anonymize_text(text, entities) == "[I-PER] habite a [I-LOC]"


def test_anonymize_text_no_entities_is_noop() -> None:
    assert anonymize_text("rien a signaler", []) == "rien a signaler"


# --- NpuBackendConfig --------------------------------------------------------------


_JBR_NPU_ENV_VARS = (
    "JBR_NPU_MODEL_ID",
    "JBR_NPU_MODEL_DIR",
    "JBR_NPU_DEVICE",
    "JBR_NPU_HOST",
    "JBR_NPU_PORT",
    "JBR_NPU_BASE_URL",
    "JBR_NPU_SEQ_LEN",
    "JBR_NPU_TIMEOUT_S",
)


def test_config_from_env_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    for var in _JBR_NPU_ENV_VARS:
        monkeypatch.delenv(var, raising=False)
    config = NpuBackendConfig.from_env()
    assert config.device == "NPU"
    assert config.host == "127.0.0.1"  # portable par défaut, jamais 0.0.0.0
    assert config.port == 8090
    assert config.base_url == "http://127.0.0.1:8090"
    assert config.seq_len == 128


def test_config_from_env_overrides(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("JBR_NPU_HOST", "0.0.0.0")
    monkeypatch.setenv("JBR_NPU_PORT", "9999")
    monkeypatch.setenv("JBR_NPU_DEVICE", "CPU")
    monkeypatch.delenv("JBR_NPU_BASE_URL", raising=False)
    config = NpuBackendConfig.from_env()
    assert config.host == "0.0.0.0"
    assert config.port == 9999
    assert config.device == "CPU"
    assert config.base_url == "http://0.0.0.0:9999"


def test_config_invalid_device_warns_and_falls_back(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """Vocabulaire fermé : une valeur hors table (`device`) n'est jamais castée en
    silence — WARN + repli sur le défaut documenté (`NPU`), jamais propagée telle
    quelle vers `openvino.Core().compile_model()`."""
    monkeypatch.setenv("JBR_NPU_DEVICE", "GPU")
    with caplog.at_level("WARNING"):
        config = NpuBackendConfig.from_env()
    assert config.device == "NPU"
    assert any("hors vocabulaire ferm" in record.message for record in caplog.records)


def test_resolve_wsl_gateway_ip_parses_default_route(monkeypatch: pytest.MonkeyPatch) -> None:
    """La passerelle est lue après `via` dans la sortie de `ip route show default`
    (sortie simulée : le test ne dépend pas de l'hôte)."""

    def fake_run(*args: object, **kwargs: object) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(
            args=["ip"], returncode=0, stdout="default via 192.0.2.1 dev eth0 proto kernel\n"
        )

    monkeypatch.setattr("jbr_inference.backends.npu.config.subprocess.run", fake_run)
    assert resolve_wsl_gateway_ip() == "192.0.2.1"


def test_resolve_wsl_gateway_ip_returns_none_when_unresolvable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Commande `ip` absente ou sans route par défaut : `None`, jamais d'exception."""

    def missing_ip(*args: object, **kwargs: object) -> subprocess.CompletedProcess[str]:
        raise FileNotFoundError("ip")

    monkeypatch.setattr("jbr_inference.backends.npu.config.subprocess.run", missing_ip)
    assert resolve_wsl_gateway_ip() is None

    def no_default_route(*args: object, **kwargs: object) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(args=["ip"], returncode=0, stdout="")

    monkeypatch.setattr("jbr_inference.backends.npu.config.subprocess.run", no_default_route)
    assert resolve_wsl_gateway_ip() is None


# --- jbr_inference/backends/npu/server.py : routage HTTP réel, encodeur FACTICE -----------------


class _FakeEncoder:
    """Duck-type de `NerEncoder` (Protocol) — aucun OpenVINO/tokenizer requis."""

    device = "CPU"
    model_id = "fake-npu-model"

    def anonymize(self, text: str) -> dict[str, object]:
        return {
            "entities": [{"text": "Test", "label": "I-PER", "start": 0, "end": 4}],
            "anonymized_text": "[I-PER] anonymise",
            "device": self.device,
        }


@pytest.fixture
def running_server():
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), _make_handler(_FakeEncoder()))
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    try:
        yield httpd.server_address
    finally:
        httpd.shutdown()
        httpd.server_close()
        thread.join(timeout=5)


def test_server_health_endpoint(running_server: tuple[str, int]) -> None:
    host, port = running_server
    conn = http.client.HTTPConnection(host, port, timeout=5)
    conn.request("GET", "/health")
    resp = conn.getresponse()
    assert resp.status == 200
    import json

    body = json.loads(resp.read())
    assert body == {"status": "ok", "device": "CPU", "model_id": "fake-npu-model"}


def test_server_anonymize_endpoint(running_server: tuple[str, int]) -> None:
    import json

    host, port = running_server
    conn = http.client.HTTPConnection(host, port, timeout=5)
    payload = json.dumps({"text": "Test"}).encode()
    conn.request("POST", "/anonymize", body=payload, headers={"Content-Type": "application/json"})
    resp = conn.getresponse()
    assert resp.status == 200
    body = json.loads(resp.read())
    assert body["anonymized_text"] == "[I-PER] anonymise"
    assert body["entities"][0]["label"] == "I-PER"


def test_server_anonymize_invalid_body_returns_400(running_server: tuple[str, int]) -> None:
    host, port = running_server
    conn = http.client.HTTPConnection(host, port, timeout=5)
    conn.request(
        "POST", "/anonymize", body=b"not json", headers={"Content-Type": "application/json"}
    )
    resp = conn.getresponse()
    assert resp.status == 400


def test_server_unknown_path_returns_404(running_server: tuple[str, int]) -> None:
    host, port = running_server
    conn = http.client.HTTPConnection(host, port, timeout=5)
    conn.request("GET", "/nope")
    resp = conn.getresponse()
    assert resp.status == 404


# --- OpenVinoNpuBackend, hors-ligne via httpx.MockTransport ------------------------


def test_health_true_when_service_responds_200() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"status": "ok", "device": "NPU", "model_id": "m"})

    backend = OpenVinoNpuBackend(_config(), transport=httpx.MockTransport(handler))
    assert backend.health() is True


def test_health_false_when_service_unreachable() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused", request=request)

    backend = OpenVinoNpuBackend(_config(), transport=httpx.MockTransport(handler))
    assert backend.health() is False


def test_available_models_reflects_health_model_id() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200, json={"status": "ok", "device": "NPU", "model_id": "ner-anonymizer-fr-int8"}
        )

    backend = OpenVinoNpuBackend(_config(), transport=httpx.MockTransport(handler))
    assert backend.available_models() == ["ner-anonymizer-fr-int8"]


def test_available_models_raises_backend_unavailable_on_network_error() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused", request=request)

    backend = OpenVinoNpuBackend(_config(), transport=httpx.MockTransport(handler))
    with pytest.raises(BackendUnavailableError):
        backend.available_models()


def test_run_maps_real_service_response() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/anonymize"
        return httpx.Response(
            200,
            json={
                "entities": [{"text": "Paris", "label": "I-LOC", "start": 14, "end": 19}],
                "anonymized_text": "Jean habite a [I-LOC]",
                "device": "NPU",
            },
        )

    backend = OpenVinoNpuBackend(_config(), transport=httpx.MockTransport(handler))
    result = backend.run(
        model="ner-anonymizer-fr-int8", task="anonymize", payload={"text": "Jean habite a Paris"}
    )
    assert result["anonymized_text"] == "Jean habite a [I-LOC]"
    assert result["entities"][0]["label"] == "I-LOC"


def test_run_raises_backend_unavailable_on_raw_network_exception() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused", request=request)

    backend = OpenVinoNpuBackend(_config(), transport=httpx.MockTransport(handler))
    with pytest.raises(BackendUnavailableError):
        backend.run(model="ner-anonymizer-fr-int8", task="anonymize", payload={"text": "salut"})


def test_generate_raises_not_implemented_npu_only_serves_anonymize() -> None:
    backend = OpenVinoNpuBackend(_config())
    with pytest.raises(NotImplementedError):
        backend.generate(model="ner-anonymizer-fr-int8", messages=[])


# --- Routage bout-en-bout via le registre réel, sans toucher au routeur -----------


def test_registry_routes_npu_model_to_npu_backend_without_router_changes() -> None:
    """Preuve du protocole neutre : le routeur
    (`jbr_inference/serving/router.py`, inchangé par l'ajout du backend NPU) dispatche vers
    l'adaptateur
    NPU rien qu'en le câblant dans le dict `backends` — aucune ligne de `router.py` ne
    connaît `OpenVinoNpuBackend`."""

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "entities": [{"text": "Lyon", "label": "I-LOC", "start": 0, "end": 4}],
                "anonymized_text": "[I-LOC]",
                "device": "NPU",
            },
        )

    registry = ModelRegistry.load()
    npu_backend = OpenVinoNpuBackend(_config(), transport=httpx.MockTransport(handler))
    router = Router(registry=registry, backends={"fake": FakeBackend(), "npu": npu_backend})

    response = router.anonymize(AnonymizeRequest(model="ner-anonymizer-fr-int8", text="Lyon"))
    assert response.model == "ner-anonymizer-fr-int8"
    assert response.entities[0].label == "I-LOC"
    assert response.anonymized_text == "[I-LOC]"


def test_registry_npu_model_returns_503_when_no_real_service_running() -> None:
    """Sans service réel (health() -> False), le routeur répond 503 propre — jamais un
    crash, jamais un 500 nu."""
    registry = ModelRegistry.load()
    # port 1 (tcpmux, réservé) : jamais un service ici.
    unreachable_backend = OpenVinoNpuBackend(_config(port=1, base_url="http://127.0.0.1:1"))
    router = Router(registry=registry, backends={"fake": FakeBackend(), "npu": unreachable_backend})

    with pytest.raises(ServingError) as exc_info:
        router.anonymize(AnonymizeRequest(model="ner-anonymizer-fr-int8", text="salut"))
    assert exc_info.value.status_code == 503
    assert exc_info.value.code == "backend_unavailable"


# --- Zéro couplage croisé avec jbr_inference/backends/gpu/ ---------------------------------------


def test_backends_npu_never_imports_gpu() -> None:
    """Vérifie statiquement qu'aucun module sous `jbr_inference/backends/npu/`
    n'importe quoi que ce soit sous `jbr_inference/backends/gpu/` — symétrique de
    `tests/test_gpu_backend.py::test_backends_gpu_never_imports_npu`."""
    py_files = sorted(NPU_MODULE_DIR.glob("*.py"))
    assert py_files, "jbr_inference/backends/npu/ doit contenir des modules Python"
    for path in py_files:
        tree = ast.parse(path.read_text(), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert "gpu" not in alias.name.split("."), (
                        f"{path}: import interdit de {alias.name!r}"
                    )
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert "gpu" not in node.module.split("."), (
                    f"{path}: import interdit depuis {node.module!r}"
                )


# --- @pytest.mark.npu : vrai service, requis local uniquement ---------------------


@pytest.mark.npu
def test_real_npu_service_anonymize() -> None:
    """Exerce le VRAI service NPU (cf. `jbr_inference/backends/npu/README.md` pour le lancer avant
    ce
    test — conversion du modèle, service Windows natif démarré, `JBR_NPU_BASE_URL`
    pointant sur l'IP de la passerelle WSL). Skippé en CI (`-m "not npu"`)."""
    config = NpuBackendConfig.from_env()
    backend = OpenVinoNpuBackend(config)
    assert backend.health() is True, (
        "service NPU indisponible — suivre jbr_inference/backends/npu/README.md"
        " avant `pytest -m npu`"
    )
    models = backend.available_models()
    assert models == [config.model_id]

    result = backend.run(
        model=config.model_id,
        task="anonymize",
        payload={"text": "Jean Dupont habite a Lyon et travaille chez Renault."},
    )
    assert isinstance(result["entities"], list)
    assert len(result["entities"]) > 0
    assert "[" in result["anonymized_text"]
