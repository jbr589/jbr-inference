# jbr_inference/backends/npu/ — OpenVINO (NPU) NER/anonymisation encoder behind the common API

NPU backend adapter: serves the `ner-anonymizer-fr-int8` model (registry
`jbr_inference/models/registry.toml`) through a **portable** OpenVINO service, proxied over HTTP by
`OpenVinoNpuBackend` (`adapter.py`) — the `Backend` protocol (`jbr_inference/serving/backends/base.py`),
nothing else. Applies the **GO NPU** verdict and the localhost seam of the feasibility study
(`docs/npu/SPIKE.md`) — to be read before any manipulation below.

## Architecture — 3 venvs, 2 OSes, 1 source code

| Component | Where | Deps | Role |
|---|---|---|---|
| `jbr_inference/serving/`, `jbr_inference/backends/npu/adapter.py`, `config.py` | WSL, **BASE** venv (`.venv`) | `httpx` (already a base dep) | Wired by default in `jbr_inference/serving/app.py` — proxies over HTTP, never imports OpenVINO. |
| `jbr_inference/backends/npu/convert_model.py` | WSL, dedicated **`.venv-npu`** venv (`uv sync --extra npu`) | `optimum-intel[openvino]`, `nncf`, `torch`, `transformers`, `sentencepiece` (heavy, dev-only) | Converts + quantises the HF model -> static OpenVINO IR. **Never** at service runtime. |
| `jbr_inference/backends/npu/server.py` (+ `config.py`, `inference.py`) | **Native Windows** today (tomorrow: Linux `intel_vpu`) | `openvino` + `tokenizers` **only** (`pip install`, not `uv`/not this repo) | Serves real inference on the NPU/CPU device. |

`server.py`/`config.py`/`inference.py` are **the same file** run in all three
contexts (`.venv-npu` as a CPU dry run on WSL, Windows venv on the real NPU) — that is what
constitutes the portability proof (see `docs/bench/proofs/npu-2026-07-21.md`), not just an
assertion.

## 1. Model chosen and conversion (WSL, `.venv-npu`)

**Model**: [`Jean-Baptiste/camembert-ner`](https://huggingface.co/Jean-Baptiste/camembert-ner)
(MIT licence, CamemBERT-base ~110M parameters) — French NER, labels `O`/`I-LOC`/`I-PER`/
`I-ORG`/`I-MISC` (**IO** scheme, with no `B-`/`I-` distinction for the start of an entity: two
adjacent entities of the same type merge into a single span in `extract_entities`,
a known limitation of the model, not an implementation bug).

```bash
cd /path/to/jbr-inference   # root of your checkout
UV_PROJECT_ENVIRONMENT=.venv-npu uv sync --extra npu --python 3.12
.venv-npu/bin/python -m jbr_inference.backends.npu.convert_model --out models/weights/ner-anonymizer-fr-int8
```

Produces (weights **not committed**, gitignored — `models/weights/`):
`openvino_model.xml`/`.bin` (INT8, static shape `[1, 128]`), `tokenizer.json`,
`id2label.json` (+ additional `save_pretrained` files, useless at runtime).

**Quantisation chosen: INT8 weights only** (`OVWeightQuantizationConfig(bits=8,
sym=True)`), NOT static weights+activations quantisation (`OVQuantizationConfig`,
SmoothQuant) — the latter raised a `RuntimeError:
Check 'convert->constant_fold(...)' failed` from OpenVINO **2026.2.1** at the `compile_model()`
of a model reshaped to a static shape (reproducible on CPU, independent of the
reshape/quantise order — tested both ways). Weight-only quantisation
compiles and infers correctly with a static shape (checked on CPU **and** NPU) and satisfies
the registry's `quant_policy = "OpenVINO INT8"`, without a calibration set. If a future
OpenVINO version fixes this bug and weights+activations quantisation is wanted
(potential latency gain), retest `OVQuantizationConfig` before reopening this choice.

**Known pitfall**: `transformers==5.0.0` breaks the slow->fast conversion of CamemBERT's
SentencePiece Unigram tokenizer (`TypeError: argument 'vocab': 'str' object
cannot be converted to 'PyTuple'`) — an upstream regression, fixed in 5.5.0. `pyproject.toml`
(`[npu]` extra) requires `transformers>=5.10,<6`: the floor covers the published advisories and
stays clear of that regression, and the real upper bound comes from `optimum-intel` itself (2.3.0
declares `transformers<5.16`). It also needs `sentencepiece` + `protobuf`
(not listed as direct deps of `optimum-intel`, but required when extracting the
SentencePiece vocabulary — without them, `AutoTokenizer.from_pretrained` fails).

## 2. Deploying the service (native Windows)

The NPU is not visible from WSL2 (no `/dev/accel*`) — the service runs on
**native Windows**, driven from WSL via interop (`powershell.exe`). The reference
source code stays in the repository checkout on the WSL side; the Windows deployment is a **copy**,
not a fork (to be redone after any change to `jbr_inference/backends/npu/{config,inference,
server}.py`).

### 2.1. Copy the code + the model to the Windows filesystem

```bash
# Deployment folder on the Windows side (%USERPROFILE%\jbr-inference-npu), seen from WSL.
# Adjust NPU_DEPLOY if you put it elsewhere.
WIN_HOME="$(wslpath "$(cmd.exe /c 'echo %USERPROFILE%' 2>/dev/null | tr -d '\r')")"
NPU_DEPLOY="$WIN_HOME/jbr-inference-npu"
mkdir -p "$NPU_DEPLOY/app/jbr_inference/backends/npu" "$NPU_DEPLOY/model"
cd /path/to/jbr-inference   # root of your checkout
cp jbr_inference/__init__.py "$NPU_DEPLOY/app/jbr_inference/__init__.py"
cp jbr_inference/backends/__init__.py "$NPU_DEPLOY/app/jbr_inference/backends/__init__.py"
cp jbr_inference/backends/npu/{__init__,config,inference,server}.py \
   "$NPU_DEPLOY/app/jbr_inference/backends/npu/"
cp models/weights/ner-anonymizer-fr-int8/{openvino_model.xml,openvino_model.bin,tokenizer.json,id2label.json} \
   "$NPU_DEPLOY/model/"
```

The PowerShell commands below refer to this same folder as
`$npuHome = Join-Path $env:USERPROFILE 'jbr-inference-npu'`.

### 2.2. Create the Windows runtime venv (minimal — never `torch`/`transformers`)

```bash
powershell.exe -Command "\$npuHome = Join-Path \$env:USERPROFILE 'jbr-inference-npu'; py -3.13 -m venv (Join-Path \$npuHome '.venv')"
powershell.exe -Command "\$npuHome = Join-Path \$env:USERPROFILE 'jbr-inference-npu'; & (Join-Path \$npuHome '.venv\Scripts\python.exe') -m pip install --upgrade pip openvino tokenizers"
```

A Windows Python 3.13 (`py` launcher) must be installed (see `docs/npu/SPIKE.md` §2 for the
version known to work). This venv is **dedicated to the product**, distinct from the throwaway venv of the feasibility
study.

### 2.3. Start the service (`0.0.0.0` bind — EXPLICIT launch override, never the code default)

```bash
powershell.exe -Command "
\$npuHome = Join-Path \$env:USERPROFILE 'jbr-inference-npu'
\$env:JBR_NPU_DEVICE='NPU'
\$env:JBR_NPU_HOST='0.0.0.0'
\$env:JBR_NPU_PORT='8090'
\$env:JBR_NPU_MODEL_DIR=(Join-Path \$npuHome 'model')
\$p = Start-Process -FilePath (Join-Path \$npuHome '.venv\Scripts\python.exe') \
  -ArgumentList '-m','jbr_inference.backends.npu.server' \
  -WorkingDirectory (Join-Path \$npuHome 'app') \
  -RedirectStandardOutput (Join-Path \$npuHome 'server.out.log') \
  -RedirectStandardError (Join-Path \$npuHome 'server.err.log') \
  -PassThru -WindowStyle Hidden
Write-Output \"PID:\$(\$p.Id)\"
"
```

**Note the PID displayed** — strict PID discipline (targeted stop only, see §5).
Check the start-up: `cat "$NPU_DEPLOY/server.out.log"` must
show `[npu-server] listening on 0.0.0.0:8090 (device=NPU, ...)`. An exception at
`compile_model(model, "NPU")` (device absent, driver broken) appears in `server.err.log`
— no silent fallback to CPU (see `docs/npu/SPIKE.md` §3).

**Security note** (inherited from the spike, not hardened since, see `docs/npu/SPIKE.md` §4 security
note): the `0.0.0.0` bind exposes the service to every network interface of the machine (LAN
included). On a fresh machine, a first launch may trigger a Windows network-access
prompt to be accepted manually. Recommended hardening (outside the scope of
this repository): scope a Windows network-access rule to the WSL subnet, or switch to
the `mirrored` network mode (`.wslconfig`) for a strict loopback bind.

## 3. WSL -> Windows localhost seam (carried over from the spike)

`localhost`/`127.0.0.1` are **unreachable** from WSL in NAT mode (behaviour confirmed
at deployment, identical to the spike) — the WSL client must resolve the default gateway
IP **dynamically** (never hard-coded, reassigned by WSL's internal DHCP):

```bash
GATEWAY_IP=$(ip route show default | awk '{print $3}')   # or jbr_inference.backends.npu.config.resolve_wsl_gateway_ip()
curl -s http://$GATEWAY_IP:8090/health
```

To consume through the common API (`jbr_inference/serving/app.py`, BASE venv, without OpenVINO):

```bash
JBR_NPU_BASE_URL="http://$GATEWAY_IP:8090" uv run uvicorn jbr_inference.serving.app:app --host 127.0.0.1 --port 8000
curl -s http://127.0.0.1:8000/v1/anonymize -H "Content-Type: application/json" \
  -d '{"model": "ner-anonymizer-fr-int8", "text": "..."}'
```

## 4. Tests

```bash
uv run pytest -q -m "not gpu and not npu"   # offline (dummy encoder, httpx MockTransport) — CI
GATEWAY_IP=$(ip route show default | awk '{print $3}')
JBR_NPU_BASE_URL="http://$GATEWAY_IP:8090" uv run pytest -m npu   # local ONLY, real service required (§2)
```

**Portability dry run (recommended before any Windows deployment)**: the same
`server.py` also runs directly on WSL/Linux with `device=CPU`, without going through
interop — useful to iterate quickly on the HTTP/inference logic:

```bash
JBR_NPU_DEVICE=CPU JBR_NPU_HOST=127.0.0.1 JBR_NPU_PORT=8091 \
  JBR_NPU_MODEL_DIR=models/weights/ner-anonymizer-fr-int8 \
  .venv-npu/bin/python -m jbr_inference.backends.npu.server
```

## 5. Clean stop + restart (for example for the bench)

```bash
# Windows side (NPU service):
powershell.exe -Command "Stop-Process -Id <PID noted in step 2.3>"
# WSL side (if a test jbr_inference/serving/app.py was started locally):
kill <PID noted when uvicorn started>
```

Strict PID discipline on both sides — never a broad `pkill`/`taskkill` (targeted stop
by PID, so as not to kill other services on the machine).

To restart later (e.g. NPU vs GPU bench): the model is already converted
(§1) and deployed (§2.1/2.2) — repeat only step 2.3 (launch) as is. If
`jbr_inference/backends/npu/{config,inference,server}.py` changed since the last deployment,
redo §2.1 (code copy) first.
