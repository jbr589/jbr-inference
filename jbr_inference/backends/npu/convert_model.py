"""INT8 conversion + quantisation, static shape `seq_len=128`.

**WSL only, dev tooling**: never at the service's runtime
(`jbr_inference/backends/npu/server.py`, which depends only on `openvino` + `tokenizers`, see
`jbr_inference/backends/npu/README.md`). This script runs in the dedicated `.venv-npu` venv
(`UV_PROJECT_ENVIRONMENT=.venv-npu uv sync --extra npu --python 3.12`), which carries the
heavy dependencies (`optimum-intel[openvino]`, `nncf`, `torch`, `transformers`,
`sentencepiece`), so all the heavy imports are local to `convert()`, never at
module level, so that this file stays harmless to parse/import from the base
venv (none of those packages is installed there).

Usage:
    UV_PROJECT_ENVIRONMENT=.venv-npu uv run --python 3.12 \\
        python -m jbr_inference.backends.npu.convert_model --out
        models/weights/ner-anonymizer-fr-int8

Produces (in `--out`, never committed; see `.gitignore` `models/weights/`):
  - `openvino_model.xml` / `openvino_model.bin`: NER encoder, **INT8** (weight
    compression, symmetric, per-channel; see the README for the choice over static
    weight+activation quantisation, which hit a reproducible runtime bug),
    **static shape `[1, seq_len]`** frozen at export (the NPU requires static shapes).
  - `tokenizer.json`: **fast** tokenizer, consumed at runtime by the pure `tokenizers`
    lib (not `transformers`/`torch`).
  - `id2label.json`: mapping integer id -> NER label (`O`, `I-PER`, `I-LOC`, `I-ORG`,
    `I-MISC` for the default model).
  - Additional files from `tokenizer.save_pretrained()` (sentencepiece.bpe.model,
    tokenizer_config.json, special_tokens_map.json): useless at runtime (which reads
    only `tokenizer.json`), kept for reproducibility/debugging on the conversion side.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

#: `Jean-Baptiste/camembert-ner`: French NER (CoNLL-like: PER/LOC/ORG/MISC, IO
#: scheme without a distinct B-/I- prefix), MIT licence, small (CamemBERT-base, ~110M
#: parameters); see `jbr_inference/backends/npu/README.md` for the reasoning behind the choice.
DEFAULT_MODEL_ID = "Jean-Baptiste/camembert-ner"
DEFAULT_SEQ_LEN = 128


def convert(model_id: str, out_dir: Path, seq_len: int) -> None:
    from optimum.intel import OVModelForTokenClassification, OVWeightQuantizationConfig
    from transformers import AutoTokenizer

    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[convert_model] exporting + INT8 quantisation (weights, sym) of {model_id!r}...")
    # OVWeightQuantizationConfig (weights only) rather than OVQuantizationConfig
    # (weights+activations, SmoothQuant): the latter raised a
    # `RuntimeError: Check 'convert->constant_fold(...)' failed` from OpenVINO 2026.2.1 at
    # compile_model() of a model reshaped to a static shape; reproducible, independent
    # of the reshape/quantize order. Weight-only quantisation (bits=8, symmetric,
    # per-channel) compiles and infers correctly with a static shape (checked on CPU and NPU,
    # see docs/bench/proofs/) and satisfies the registry's `quant_policy = "OpenVINO INT8"`, without
    # needing a calibration set (ratio=1.0, no mixed precision).
    qconfig = OVWeightQuantizationConfig(bits=8, sym=True)
    model = OVModelForTokenClassification.from_pretrained(
        model_id, export=True, quantization_config=qconfig
    )
    model.model.reshape({"input_ids": [1, seq_len], "attention_mask": [1, seq_len]})
    model.save_pretrained(str(out_dir))

    print("[convert_model] exporting tokenizer (fast, tokenizer.json)...")
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    tokenizer.save_pretrained(str(out_dir))

    id2label = {str(k): v for k, v in model.config.id2label.items()}
    (out_dir / "id2label.json").write_text(json.dumps(id2label, ensure_ascii=False, indent=2))

    print(f"[convert_model] OK -> {out_dir} (seq_len={seq_len})")
    for produced in sorted(out_dir.iterdir()):
        print(f"  {produced.name}: {produced.stat().st_size} bytes")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-id", default=DEFAULT_MODEL_ID, help="Source HF model")
    parser.add_argument("--out", type=Path, required=True, help="Output directory (IR + tokenizer)")
    parser.add_argument(
        "--seq-len", type=int, default=DEFAULT_SEQ_LEN, help="Static sequence length"
    )
    args = parser.parse_args()
    convert(args.model_id, args.out, args.seq_len)


if __name__ == "__main__":
    main()
