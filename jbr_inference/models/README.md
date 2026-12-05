# jbr_inference/models/ — model->backend registry + quantisation policies

Model->backend registry (closed vocabulary, WARN + discard when outside the table) and
quantisation policies.

## Registry (`registry.toml`, loaded by `registry.py`)

Each `[[models]]` entry:

| field          | type                        | role                                               |
|-----------------|------------------------------|------------------------------------------------------|
| `model_id`      | str                          | public identifier, exposed by `GET /v1/models`      |
| `backend`       | `gpu \| npu \| fake`          | **closed vocabulary** — outside the table => WARN + entry discarded |
| `task`          | `chat \| anonymize`           | **closed vocabulary** — outside the table => WARN + entry discarded |
| `quant_policy`  | free str, documented here     | quantisation regime applied to the model             |
| `endpoint`      | free table                   | backend-specific parameters (`base_url`, ...)   |

An entry whose `backend` or `task` falls outside the closed vocabulary is **never**
silently cast: it is discarded at load time and an explicit `WARNING`
is logged (`jbr_inference.models.registry`), with the `model_id` and the file source —
covered by `tests/test_registry.py`.

The registry is the **only** routing source (`jbr_inference/serving/router.py`): adding
a `backend = "gpu"` entry and a `backend = "npu"` entry gives rise to the
mixed mode, without a single line of code coupling the two backends to each other.

## Quantisation policies per backend

- **GPU (llama.cpp-server, GGUF)** — **Q4_K_M** quantisation by default for
  a 7-8B LLM (a proven quality/VRAM trade-off): weights ≈ 4.5-5 GB, fits
  comfortably in the **12 GB of VRAM** of the RTX 3060 with the context.
  Other GGUF variants (Q5_K_M, Q8_0) remain possible per registry
  entry if the VRAM allows; the choice is documented case by case in
  the `quant_policy` of the entry concerned.
- **NPU (OpenVINO)** — **INT8** quantisation (even **INT4** for the larger
  encoders) via conversion to OpenVINO IR, with **mandatory static
  shapes** (fixed `seq_len = 128`). The NPU does not compile a dynamic
  shape: every input is padded/truncated to 128 tokens ahead of
  inference, never left at variable size.
- **fake** — no quantisation (`quant_policy = "none"`): an in-memory
  backend, never a real loaded model.

**Model weights are never committed** (`*.gguf`, `*.onnx`,
`*.xml` — see the root `.gitignore`): they are acquired by runbook (see the
GPU and NPU backend READMEs). `registry.toml` already documents the `gpu`/`npu` entries
planned as routing placeholders (endpoint + quant_policy), so that the
contract is testable before these backends actually exist.
