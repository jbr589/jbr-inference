"""Service HTTP portable de l'encodeur NER/anonymisation OpenVINO.

**Stdlib PUR côté HTTP** (`http.server`) : ni FastAPI ni httpx dans ce module — le
runtime NPU (Windows natif aujourd'hui, Linux `intel_vpu` demain) ne doit dépendre QUE de
`openvino` + `tokenizers` (jamais `torch`/`transformers` au runtime, cf.
`jbr_inference/backends/npu/README.md`), pour rester un `pip install` minimal sur une machine cible
sans toolchain de dev Python lourde. `openvino`/`tokenizers`/`numpy` ne sont importés
QUE dans `OpenVinoNerEncoder` (chargement paresseux) — ce module s'importe donc pour ses
tests de routage HTTP (`tests/test_npu_backend.py`) sans que ces paquets soient installés.

**Portabilité Linux DURE** : aucune API Windows-only. `pathlib.Path` pour tout chemin,
host/port/device/dossier modèle exclusivement via `NpuBackendConfig` (jamais en dur).
Le bind `0.0.0.0` nécessaire à la couture WSL->Windows (cf. `docs/npu/SPIKE.md` §4) est un
override explicite `JBR_NPU_HOST=0.0.0.0` de la commande de LANCEMENT documentée
(`jbr_inference/backends/npu/README.md`) — jamais un défaut de ce module (défaut portable
`127.0.0.1`, cf. `jbr_inference/backends/npu/config.py`).

Lancement (portable) :
    python -m jbr_inference.backends.npu.server
ou directement (le shim `sys.path` ci-dessous rend aussi ceci possible — utile pour
l'interop Windows où le lancement se fait via `powershell.exe` sur un chemin de fichier
direct plutôt qu'un module) :
    python jbr_inference/backends/npu/server.py
"""

from __future__ import annotations

import json
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Protocol

# Shim portable (aucune API Windows-only) : permet `python jbr_inference/backends/npu/server.py`
# (chemin direct) en plus de `python -m jbr_inference.backends.npu.server` — insère la racine du
# repo
# (parent du paquet `jbr_inference`) dans sys.path avant les imports internes, pour que
# `from jbr_inference.backends.npu... import ...` résolve quel que soit le mode d'invocation.
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from jbr_inference.backends.npu.config import NpuBackendConfig  # noqa: E402
from jbr_inference.backends.npu.inference import (  # noqa: E402
    TokenPrediction,
    anonymize_text,
    extract_entities,
    pad_or_truncate,
)


class NerEncoder(Protocol):
    """Interface minimale attendue par `_make_handler` — permet de tester le routage
    HTTP (`tests/test_npu_backend.py`) avec un encodeur factice, sans OpenVINO."""

    @property
    def device(self) -> str: ...

    @property
    def model_id(self) -> str: ...

    def anonymize(self, text: str) -> dict[str, object]: ...


class OpenVinoNerEncoder:
    """Charge le modèle OpenVINO + le tokenizer une fois, sert l'inférence réelle.

    Device demandé explicitement (jamais `"AUTO"`) — cf. `docs/npu/SPIKE.md` §3 : OpenVINO ne
    redirige jamais silencieusement un device explicite, soit il compile et exécute sur
    CE device, soit l'appel lève une exception. Le `device` effectif renvoyé par
    `/health` est donc bien celui réellement utilisé, jamais une valeur affichée sans
    garantie.
    """

    def __init__(self, config: NpuBackendConfig) -> None:
        import openvino as ov
        from tokenizers import Tokenizer

        self._config = config
        model_dir = Path(config.model_dir)

        core = ov.Core()
        available = core.available_devices
        if config.device not in available:
            raise RuntimeError(
                f"device {config.device!r} absent de core.available_devices={available!r} "
                f"(model_dir={model_dir})"
            )
        model = core.read_model(str(model_dir / "openvino_model.xml"))
        # Le modèle est déjà exporté avec une shape statique [1, seq_len] par
        # jbr_inference/backends/npu/convert_model.py — reshape défensif idempotent
        # (jamais de shape dynamique côté NPU, même par accident).
        model.reshape({"input_ids": [1, config.seq_len], "attention_mask": [1, config.seq_len]})
        self._compiled = core.compile_model(model, config.device)

        self._tokenizer = Tokenizer.from_file(str(model_dir / "tokenizer.json"))
        pad_id = self._tokenizer.token_to_id("<pad>")
        self._pad_id = pad_id if pad_id is not None else 1
        self._tokenizer.enable_padding(
            pad_id=self._pad_id, pad_token="<pad>", length=config.seq_len
        )
        self._tokenizer.enable_truncation(max_length=config.seq_len)

        self._id2label: dict[int, str] = {
            int(k): v for k, v in json.loads((model_dir / "id2label.json").read_text()).items()
        }

    @property
    def device(self) -> str:
        return self._config.device

    @property
    def model_id(self) -> str:
        return self._config.model_id

    def anonymize(self, text: str) -> dict[str, object]:
        import numpy as np

        encoding = self._tokenizer.encode(text)
        # pad_or_truncate reste le filet défensif final
        # même si enable_padding/enable_truncation ci-dessus l'appliquent déjà en amont.
        input_ids = pad_or_truncate(
            list(encoding.ids), seq_len=self._config.seq_len, pad_id=self._pad_id
        )
        attention_mask = list(encoding.attention_mask)[: self._config.seq_len]
        offsets = list(encoding.offsets)[: self._config.seq_len]

        ids_arr = np.array([input_ids], dtype=np.int64)
        mask_arr = np.array([attention_mask], dtype=np.int64)
        result = self._compiled({"input_ids": ids_arr, "attention_mask": mask_arr})
        logits = result[self._compiled.output(0)][0]

        predictions = [
            TokenPrediction(
                label=self._id2label[int(row.argmax())],
                start=offsets[i][0],
                end=offsets[i][1],
            )
            for i, row in enumerate(logits)
        ]
        entities = extract_entities(predictions, text=text)
        return {
            "entities": entities,
            "anonymized_text": anonymize_text(text, entities),
            "device": self._config.device,
        }


def _make_handler(encoder: NerEncoder) -> type[BaseHTTPRequestHandler]:
    """Construit la classe `Handler` fermée sur `encoder` (réel ou factice, cf.
    `NerEncoder` — c'est ce qui permet de tester ce routage HTTP hors-ligne)."""

    class Handler(BaseHTTPRequestHandler):
        def _write_json(self, status: int, payload: dict[str, object]) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            if self.path == "/health":
                self._write_json(
                    200,
                    {"status": "ok", "device": encoder.device, "model_id": encoder.model_id},
                )
                return
            self._write_json(
                404, {"error": {"message": f"unknown path {self.path!r}", "code": "not_found"}}
            )

        def do_POST(self) -> None:
            if self.path != "/anonymize":
                self._write_json(
                    404, {"error": {"message": f"unknown path {self.path!r}", "code": "not_found"}}
                )
                return
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length else b"{}"
            try:
                body = json.loads(raw)
                text = body["text"]
            except (json.JSONDecodeError, KeyError, TypeError) as exc:
                error = {"message": f"invalid request body: {exc}", "code": "invalid_request"}
                self._write_json(400, {"error": error})
                return
            self._write_json(200, encoder.anonymize(text))

        def log_message(self, format: str, *args: object) -> None:
            # Log minimal sur stderr (pas de fichier — portable WSL/Windows/Linux)
            # plutôt que le format par défaut de BaseHTTPRequestHandler.
            sys.stderr.write(f"[npu-server] {self.address_string()} - {format % args}\n")

    return Handler


def serve(config: NpuBackendConfig, *, encoder: NerEncoder | None = None) -> None:
    """Charge le modèle (sauf `encoder` déjà fourni — tests) et sert jusqu'à interruption."""
    resolved_encoder = encoder if encoder is not None else OpenVinoNerEncoder(config)
    handler = _make_handler(resolved_encoder)
    httpd = ThreadingHTTPServer((config.host, config.port), handler)
    print(
        f"[npu-server] listening on {config.host}:{config.port} "
        f"(device={resolved_encoder.device}, model={resolved_encoder.model_id}, "
        f"model_dir={config.model_dir})",
        flush=True,
    )
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()


def main() -> None:
    serve(NpuBackendConfig.from_env())


if __name__ == "__main__":
    main()
