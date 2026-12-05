# jbr_inference/bench/ — common NPU vs GPU comparison harness

**Common** measurement harness (latency, throughput, quality) that exercises **both real
backends through the common API** (`jbr_inference/serving/app.py`) — never the backend services
directly. It is the proof that the `registry -> router -> adapter` routing
works for both backends within the **same** serving process, not only taken
separately (see `docs/bench/proofs/gpu-2026-07-21.md` and `docs/bench/proofs/npu-2026-07-21.md`
for the real-execution proofs per backend).

- `runner.py` — module + CLI (`python -m jbr_inference.bench.runner`). **Pure** functions
  (`percentiles`, `approx_token_count`, `summarize`, `render_markdown`) testable
  offline; network/disk I/O isolated in `run_chat_bench`/`run_anonymize_bench`/
  `write_report`/`main`.
- `docs/bench/results/` — committed comparison reports (`<date>.md` + `.json`), the
  real-execution proof of the harness (outside the installed package).
- `docs/bench/proofs/` — real-execution proofs per backend (outside the installed package).

## Methodology

One HTTP request per **fictitious** sample, latency timed as wall-clock on the
client side, against the common API (`POST /v1/chat/completions` for the GPU target,
`POST /v1/anonymize` for the NPU target).

**Common in shape, not in workload**: GPU and NPU run **different
tasks** (generative `chat` LLM vs `anonymize` encoder) — the harness is common
through its methodology and capture format (p50/p95 latency, throughput, quality
check, raw outputs), **not** through an identical workload. Throughputs are therefore
**not** comparable one-to-one: tokens/s (GPU) and requests/s (NPU) measure different
things. A **same-model cross-device** comparison is explicitly
noted as **V-next**.

- **Latency**: p50/p95 (nearest-rank, no interpolation) over the successful requests.
- **Throughput**:
  - GPU (`chat`): `throughput_tokens_per_s_approx` — an **estimate** (~4
    characters/token, NOT a real tokenizer). The common API returns `usage` at zero
    today (`jbr_inference/serving/router.py`, comment "Real token counting is out of scope
    for the fake/contract" — never wired to the real backends): the harness calls the common API, not the
    llama.cpp server directly, so it has no access to the GPU tokenizer's real token count. The only
    **exact** tokens/s measurement (real tokenizer, direct port 8081) remains the one already
    captured in `docs/bench/proofs/gpu-2026-07-21.md` (**~30 real tok/s**) — this report
    references it, it does not replace it.
  - NPU (`anonymize`): `throughput_requests_per_s` — real throughput (no estimate
    needed, the task has no notion of an output token).
- **Quality**:
  - LLM: answer to a prompt with a known answer (e.g. capital of a country, simple
    arithmetic) — PASS if an expected substring appears in the answer.
  - Encoder: the expected fictitious entities (person name, city) are
    detected in `entities[].text` — PASS if every expected substring is
    found, **regardless of the exact label** (the label vocabulary differs
    between the real model's IO schema — `I-PER`/`I-LOC`/`I-ORG`/`I-MISC` — and
    the fake backend's heuristic — `FAKE_PII`).
- **Bench data**: prompts and NER texts **entirely fictitious**, public,
  generic (`DEFAULT_CHAT_SAMPLES`/`DEFAULT_ANONYMIZE_SAMPLES` in `runner.py`) —
  never real data. The samples are in French because the NER model is a French-language model.
- **Graceful degradation**: an unavailable target (503 `backend_unavailable`, or
  low-level network failure) is captured as a `status="unavailable"` result,
  never an exception that interrupts the harness or makes the other targets fail.

## Launch procedure (real bench, local only)

Requires **both** real backends to be already installed (see `jbr_inference/backends/gpu/README.md`,
`jbr_inference/backends/npu/README.md`) — the bench reuses the model already downloaded/converted and
the venv already ready; only the **launch** steps need to be redone.

### 1. Start the GPU backend (WSL, `.venv-gpu`)

```bash
cd /path/to/jbr-inference   # root of your checkout
python3 -c "
from jbr_inference.backends.gpu.config import GpuBackendConfig
from jbr_inference.backends.gpu.server import launch
proc = launch(GpuBackendConfig.from_env())
print('PID GPU:', proc.pid)
"
```

Wait for `INFO: Uvicorn running on http://127.0.0.1:8081` (see
`jbr_inference/backends/gpu/README.md` §3). **Note the PID.**

### 2. Start the NPU service (native Windows, via interop from WSL)

Follow `jbr_inference/backends/npu/README.md` §2.3 (deployment already in place, only the
`Start-Process` command needs to be replayed):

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
Write-Output \"PID NPU:\$(\$p.Id)\"
"
```

**Note the PID.** Resolve the WSL gateway IP (localhost seam, see
`jbr_inference/backends/npu/README.md` §3):

```bash
GATEWAY_IP=$(ip route show default | awk '{print $3}')
curl -s http://$GATEWAY_IP:8090/health   # {"status": "ok", "device": "NPU", ...}
```

### 3. Start the common API (BASE venv — serves BOTH backends at once)

```bash
cd /path/to/jbr-inference   # root of your checkout
JBR_NPU_BASE_URL="http://$GATEWAY_IP:8090" uv run uvicorn jbr_inference.serving.app:app --host 127.0.0.1 --port 8000 &
echo "PID serving: $!"
```

`jbr_inference/serving/app.py::create_app()` wires `gpu` (default config, port 8081) and `npu`
(`JBR_NPU_BASE_URL` above) in the **same** process — a single `base_url` for the
harness, both targets routed by the registry (`jbr_inference/models/registry.toml`).

### 4. Run the bench

```bash
uv run python -m jbr_inference.bench.runner --targets gpu npu --base-url http://127.0.0.1:8000
```

Writes `docs/bench/results/<UTC date>.md` + `.json`. Options: `--targets fake` (against the
fake backend, without starting anything on the GPU/NPU side); `--out-dir`; `--date` (default: today's
UTC date); `--timeout-s`.

### 5. Clean stop

Strict PID discipline — never a broad `pkill`/`taskkill` (targeted stop by PID, so as not to
kill other services on the machine):

```bash
kill <PID serving>
kill <PID GPU>
powershell.exe -Command "Stop-Process -Id <PID NPU>"
```

## Tests

```bash
uv run pytest -q -m "not gpu and not npu"   # tests/test_bench_runner.py — offline, against the fake
```

The harness has **no** dedicated `@pytest.mark.gpu`/`@pytest.mark.npu` test: it only
calls the common API, already covered by these markers in
`tests/test_gpu_backend.py`/`tests/test_npu_backend.py`. The real-execution proof
of the harness itself is the **committed report** (`docs/bench/results/`), not an
additional local pytest test.
