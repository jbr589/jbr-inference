# SSE streaming proof — 2026-07-22

The recorded outputs, model replies included, are reproduced verbatim.

## Context

- **Scope**: SSE streaming for `POST /v1/chat/completions`
- **Date**: 2026-07-22T19:57:26Z
- **Hardware**: NVIDIA GeForce RTX 3060 (12,288 MiB VRAM), WSL2 Ubuntu 24.04
- **Model**: SmolLM2-135M-Instruct-Q4_K_M (alias `smollm2-135m-instruct-q4km`, 98 MiB)
- **Proof server port**: 8191 (separate port, never 8000 nor a port already in use)
- **Server PID**: 1506722 (stopped at the end of the test)
- **Prompt** (fictitious): "Count from 1 to 5."

## Method

llama.cpp-server started manually via `jbr_inference/backends/gpu/server.py`
(`build_launch_command`) on port 8191, with the CUDA `LD_LIBRARY_PATH`
(`nvidia/cublas/lib`, `nvidia/cuda_runtime/lib`, etc. — see `_cuda_ld_library_path`).

Request captured with `curl -N` (no-buffer):

```
curl -sN -X POST http://127.0.0.1:8191/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"smollm2-135m-instruct-q4km","messages":[{"role":"user","content":"Count from 1 to 5."}],"stream":true,"max_tokens":60}'
```

## SSE chunks observed (timestamped from t=0)

Each line shows the time delta since the start of the request:

| t (ms) | delta.content     | finish_reason |
|--------|-------------------|---------------|
| t+245  | (role: assistant) | null          |
| t+246  | `` ` ``           | null          |
| t+287  | `1`               | null          |
| t+293  | `,`               | null          |
| t+296  | ` `               | null          |
| t+299  | `2`               | null          |
| t+301  | `,`               | null          |
| t+304  | ` `               | null          |
| t+307  | `3`               | null          |
| t+310  | `,`               | null          |
| t+312  | ` `               | null          |
| t+314  | `4`               | null          |
| t+318  | `,`               | null          |
| t+320  | ` `               | null          |
| t+322  | `5`               | null          |
| t+325  | `` `, ``          | null          |
| t+328  | ` which`          | null          |
| t+331  | ` is`             | null          |
| t+334  | ` the`            | null          |
| t+337  | ` number`         | null          |
| t+339  | ` of`             | null          |
| t+342  | ` steps`          | null          |
| t+345  | ` needed`         | null          |
| t+347  | ` to`             | null          |
| t+350  | ` reach`          | null          |
| t+353  | ` from`           | null          |
| t+355  | ` `               | null          |
| t+358  | `1`               | null          |
| t+361  | ` to`             | null          |
| t+365  | ` `               | null          |
| t+367  | `5`               | null          |
| t+370  | `.`               | null          |
| t+372  | (delta: {})       | stop          |
| t+373  | `[DONE]`          | —             |

**Total duration**: ~373 ms. **Number of chunks**: 33 (including 1 role opening, 31 content, 1 final stop).

## Shape of an SSE event (example chunk #3)

```
data: {"id": "chatcmpl-bf436b12-9e91-4bf7-a83b-dfc3ab2ea837", "model": "smollm2-135m-instruct-q4km", "created": 1784750246, "object": "chat.completion.chunk", "choices": [{"index": 0, "delta": {"content": "1"}, "logprobs": null, "finish_reason": null}]}
```

## Observations

1. **Progressiveness confirmed**: tokens arrive one by one (~3-5 ms apart),
   never buffered. The timestamp difference between the first and the last chunk is 127 ms
   (t+246 to t+373), with many distinct timestamps.

2. **OpenAI-conformant shape**: `object="chat.completion.chunk"`, `choices[0].delta.content`,
   `finish_reason=null` during the stream, `finish_reason="stop"` on the final chunk,
   followed by `data: [DONE]`.

3. **Opening header**: first chunk = `delta: {role: "assistant"}`, OpenAI-conformant.

4. **Clean termination**: last event `data: [DONE]` confirms the end of the stream.

5. **No usage** in the chunks (documented deviation, V1 debt — consistent with `Usage(0,0,0)`
   of the blocking path).

## Documented deviations

- `usage` absent from the chunks (V1 — explicit debt, consistent with the blocking path).
- `logprobs: null` present in the chunks (emitted by llama.cpp-server, ignored by the relay).
- The `LlamaCppGpuBackend.generate_stream()` relay yields only non-empty `delta.content` —
  the opening chunk (`role: assistant`) is created by the router, not relayed from llama.cpp.

## Validation of the full stack

The `@pytest.mark.gpu::test_gpu_stream_yields_multiple_chunks` test reproduces this proof
programmatically. The offline tests (`tests/test_streaming.py`) validate the full
contract (175 green tests, `uv run pytest -q -m "not gpu and not npu"`).
