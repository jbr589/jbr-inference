"""Spike jetable — sonde inference NPU OpenVINO, shape statique seq_len=128.

Execute tel quel dans un venv Windows natif portant `openvino` installe (voir
docs/npu/SPIKE.md pour la procedure exacte). Ne fait PAS partie du
backend de production : script de sonde ponctuel, conserve comme
preuve committee de l'execution reelle capturee au spike.

Construit un tout petit graphe en memoire (pas de fichier modele externe) :
    input  f32 [1, 128]   (simule un batch de 128 embeddings scalaires)
    -> MatMul avec une matrice de poids constante [128, 32]
    -> Add d'un biais constant [32]
    -> Softmax
    output f32 [1, 32]

Objectif : prouver que le device "NPU" compile ET execute reellement ce
graphe avec une shape statique, pas un repli CPU silencieux. Aucun chemin
Windows-only : portable vers un device "NPU" Linux (intel_vpu) sans
modification (cf. analyse portabilite dans SPIKE.md).
"""

import sys
import time

import numpy as np
import openvino as ov
from openvino import opset13 as ops

SEQ_LEN = 128
HIDDEN = 32


def build_model() -> ov.Model:
    input_node = ops.parameter([1, SEQ_LEN], dtype=np.float32, name="input_ids_embed")
    rng = np.random.default_rng(42)
    weight = ops.constant(rng.standard_normal((SEQ_LEN, HIDDEN)).astype(np.float32))
    bias = ops.constant(rng.standard_normal((HIDDEN,)).astype(np.float32))
    matmul = ops.matmul(input_node, weight, transpose_a=False, transpose_b=False)
    added = ops.add(matmul, bias)
    result = ops.softmax(added, axis=1)
    return ov.Model([result], [input_node], "npu_spike_static_seqlen128")


def run_on_device(core: ov.Core, model: ov.Model, device: str) -> None:
    print(f"--- device={device} ---")
    t0 = time.perf_counter()
    compiled = core.compile_model(model, device)
    t1 = time.perf_counter()
    print(f"compile OK en {t1 - t0:.3f}s sur {device}")

    infer_request = compiled.create_infer_request()
    x = np.ones((1, SEQ_LEN), dtype=np.float32)
    t2 = time.perf_counter()
    result = infer_request.infer({0: x})
    t3 = time.perf_counter()
    out = result[compiled.output(0)]
    print(f"infer OK en {t3 - t2:.4f}s — output.shape={out.shape} dtype={out.dtype}")
    print(f"output.sum={out.sum():.6f} (softmax => attendu ~1.0)")
    assert out.shape == (1, HIDDEN)
    assert abs(out.sum() - 1.0) < 1e-3, "softmax output ne somme pas a 1 -- suspect"
    print(f"OK: {device} a bien execute l'inference (pas un repli silencieux).")


def main() -> int:
    core = ov.Core()
    print("available_devices:", core.available_devices)
    for d in core.available_devices:
        try:
            print(d, "->", core.get_property(d, "FULL_DEVICE_NAME"))
        except Exception as exc:  # noqa: BLE001 - sonde, on veut voir l'erreur
            print(d, "-> (FULL_DEVICE_NAME indisponible)", exc)

    if "NPU" not in core.available_devices:
        print("NPU absent de available_devices -- ABORT", file=sys.stderr)
        return 1

    model = build_model()
    run_on_device(core, model, "NPU")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
