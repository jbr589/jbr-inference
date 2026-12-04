"""Conversion + quantization INT8, shape statique `seq_len=128`.

**WSL uniquement, outillage de dev** — jamais au runtime du service
(`jbr_inference/backends/npu/server.py`, qui ne dépend que d'`openvino` + `tokenizers`, cf.
`jbr_inference/backends/npu/README.md`). Ce script tourne dans le venv dédié `.venv-npu`
(`UV_PROJECT_ENVIRONMENT=.venv-npu uv sync --extra npu --python 3.12`), qui porte les
dépendances lourdes (`optimum-intel[openvino]`, `nncf`, `torch`, `transformers`,
`sentencepiece`) — tous les imports lourds sont donc locaux à `convert()`, jamais au
niveau module, pour que ce fichier reste inoffensif à parser/importer depuis le venv de
base (aucun de ces paquets n'y est installé).

Usage :
    UV_PROJECT_ENVIRONMENT=.venv-npu uv run --python 3.12 \\
        python -m jbr_inference.backends.npu.convert_model --out
        models/weights/ner-anonymizer-fr-int8

Produit (dans `--out`, jamais committé — cf. `.gitignore` `models/weights/`) :
  - `openvino_model.xml` / `openvino_model.bin` : encodeur NER, **INT8** (compression des
    poids, symétrique, per-channel — cf. README pour le choix face à la quantization
    statique poids+activations, qui a heurté un bug runtime reproductible),
    **shape statique `[1, seq_len]`** figée à l'export (le NPU exige des shapes statiques).
  - `tokenizer.json` : tokenizer **fast**, consommé au runtime par la lib `tokenizers`
    pure (pas `transformers`/`torch`).
  - `id2label.json` : mapping id entier -> label NER (`O`, `I-PER`, `I-LOC`, `I-ORG`,
    `I-MISC` pour le modèle par défaut).
  - Fichiers additionnels de `tokenizer.save_pretrained()` (sentencepiece.bpe.model,
    tokenizer_config.json, special_tokens_map.json) : inutiles au runtime (qui ne lit
    que `tokenizer.json`), laissés pour la reproductibilité/débogage côté conversion.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

#: `Jean-Baptiste/camembert-ner` — NER français (CoNLL-like : PER/LOC/ORG/MISC, schéma
#: IO sans préfixe B-/I- distinct), licence MIT, petit (CamemBERT-base, ~110M
#: paramètres) — cf. `jbr_inference/backends/npu/README.md` pour la justification du choix.
DEFAULT_MODEL_ID = "Jean-Baptiste/camembert-ner"
DEFAULT_SEQ_LEN = 128


def convert(model_id: str, out_dir: Path, seq_len: int) -> None:
    from optimum.intel import OVModelForTokenClassification, OVWeightQuantizationConfig
    from transformers import AutoTokenizer

    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[convert_model] export + quantization INT8 (poids, sym) de {model_id!r}...")
    # OVWeightQuantizationConfig (poids uniquement) plutôt que OVQuantizationConfig
    # (poids+activations, SmoothQuant) : cette dernière a levé une
    # `RuntimeError: Check 'convert->constant_fold(...)' failed` d'OpenVINO 2026.2.1 au
    # compile_model() d'un modèle reshape en shape statique — reproductible, indépendant
    # de l'ordre reshape/quantize. La quantization poids-seule (bits=8, symétrique,
    # per-channel) compile et infère correctement en shape statique (vérifié CPU et NPU,
    # cf. docs/bench/proofs/) et satisfait `quant_policy = "OpenVINO INT8"` du registre — sans
    # nécessiter de jeu de calibration (ratio=1.0, pas de mixed precision).
    qconfig = OVWeightQuantizationConfig(bits=8, sym=True)
    model = OVModelForTokenClassification.from_pretrained(
        model_id, export=True, quantization_config=qconfig
    )
    model.model.reshape({"input_ids": [1, seq_len], "attention_mask": [1, seq_len]})
    model.save_pretrained(str(out_dir))

    print("[convert_model] export tokenizer (fast, tokenizer.json)...")
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    tokenizer.save_pretrained(str(out_dir))

    id2label = {str(k): v for k, v in model.config.id2label.items()}
    (out_dir / "id2label.json").write_text(json.dumps(id2label, ensure_ascii=False, indent=2))

    print(f"[convert_model] OK -> {out_dir} (seq_len={seq_len})")
    for produced in sorted(out_dir.iterdir()):
        print(f"  {produced.name}: {produced.stat().st_size} octets")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-id", default=DEFAULT_MODEL_ID, help="Modèle HF source")
    parser.add_argument(
        "--out", type=Path, required=True, help="Dossier de sortie (IR + tokenizer)"
    )
    parser.add_argument(
        "--seq-len", type=int, default=DEFAULT_SEQ_LEN, help="Longueur de séquence statique"
    )
    args = parser.parse_args()
    convert(args.model_id, args.out, args.seq_len)


if __name__ == "__main__":
    main()
