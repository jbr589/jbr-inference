"""Portable HTTP service of the OpenVINO NER/anonymisation encoder.

**PURE stdlib on the HTTP side** (`http.server`): neither FastAPI nor httpx in this module. The
NPU runtime (native Windows today, Linux `intel_vpu` tomorrow) must depend ONLY on
`openvino` + `tokenizers` (never `torch`/`transformers` at runtime, see
`jbr_inference/backends/npu/README.md`), so as to remain a minimal `pip install` on a target machine
without a heavy Python dev toolchain. `openvino`/`tokenizers`/`numpy` are imported
ONLY in `OpenVinoNerEncoder` (lazy loading), so this module imports for its
HTTP routing tests (`tests/test_npu_backend.py`) without those packages installed.

**HARD Linux portability**: no Windows-only API. `pathlib.Path` for every path,
host/port/device/model directory exclusively via `NpuBackendConfig` (never hard-coded).
The `0.0.0.0` bind needed by the WSL->Windows seam (see `docs/npu/SPIKE.md` §4) is an
explicit `JBR_NPU_HOST=0.0.0.0` override of the documented LAUNCH command
(`jbr_inference/backends/npu/README.md`), never a default of this module (portable default
`127.0.0.1`, see `jbr_inference/backends/npu/config.py`).

Launch (portable):
    python -m jbr_inference.backends.npu.server
or directly (the `sys.path` shim below makes this possible too, useful for
Windows interop where the launch goes through `powershell.exe` on a direct
file path rather than a module):
    python jbr_inference/backends/npu/server.py
"""

from __future__ import annotations

import json
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Protocol

# Portable shim (no Windows-only API): allows `python jbr_inference/backends/npu/server.py`
# (direct path) in addition to `python -m jbr_inference.backends.npu.server`; inserts the repo
# root
# (parent of the `jbr_inference` package) into sys.path before the internal imports, so that
# `from jbr_inference.backends.npu... import ...` resolves whatever the invocation mode.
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
    """Minimal interface expected by `_make_handler`; lets the HTTP routing be tested
    (`tests/test_npu_backend.py`) with a dummy encoder, without OpenVINO."""

    @property
    def device(self) -> str: ...

    @property
    def model_id(self) -> str: ...

    def anonymize(self, text: str) -> dict[str, object]: ...


class OpenVinoNerEncoder:
    """Load the OpenVINO model + the tokenizer once, serve real inference.

    Device requested explicitly (never `"AUTO"`); see `docs/npu/SPIKE.md` §3: OpenVINO never
    silently redirects an explicit device, either it compiles and runs on
    THAT device, or the call raises an exception. The effective `device` returned by
    `/health` is therefore indeed the one actually used, never a value displayed without
    a guarantee.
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
                f"device {config.device!r} not in core.available_devices={available!r} "
                f"(model_dir={model_dir})"
            )
        model = core.read_model(str(model_dir / "openvino_model.xml"))
        # The model is already exported with a static shape [1, seq_len] by
        # jbr_inference/backends/npu/convert_model.py; defensive idempotent reshape
        # (never a dynamic shape on the NPU side, even by accident).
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
        # pad_or_truncate remains the final defensive safety net
        # even though enable_padding/enable_truncation above already apply it upstream.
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
    """Build the `Handler` class closed over `encoder` (real or dummy, see
    `NerEncoder`; this is what lets this HTTP routing be tested offline)."""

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
            # Minimal log on stderr (no file, portable across WSL/Windows/Linux)
            # rather than the default format of BaseHTTPRequestHandler.
            sys.stderr.write(f"[npu-server] {self.address_string()} - {format % args}\n")

    return Handler


def serve(config: NpuBackendConfig, *, encoder: NerEncoder | None = None) -> None:
    """Load the model (unless `encoder` is already provided: tests) and serve until interrupted."""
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
