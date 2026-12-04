# Preuve streaming SSE — 2026-07-22

## Contexte

- **Périmètre** : streaming SSE `POST /v1/chat/completions`
- **Date** : 2026-07-22T19:57:26Z
- **Materiel** : NVIDIA GeForce RTX 3060 (12 288 MiB VRAM), WSL2 Ubuntu 24.04
- **Modele** : SmolLM2-135M-Instruct-Q4_K_M (alias `smollm2-135m-instruct-q4km`, 98 MiB)
- **Port du serveur de preuve** : 8191 (port separe, jamais 8000 ni un port déjà utilisé)
- **PID du serveur** : 1506722 (stoppe a la fin du test)
- **Prompt** (fictif) : "Count from 1 to 5."

## Methode

Serveur llama.cpp-server lance manuellement via `jbr_inference/backends/gpu/server.py`
(`build_launch_command`) sur port 8191, avec `LD_LIBRARY_PATH` CUDA
(`nvidia/cublas/lib`, `nvidia/cuda_runtime/lib`, etc. — cf. `_cuda_ld_library_path`).

Requete capturee avec `curl -N` (no-buffer) :

```
curl -sN -X POST http://127.0.0.1:8191/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"smollm2-135m-instruct-q4km","messages":[{"role":"user","content":"Count from 1 to 5."}],"stream":true,"max_tokens":60}'
```

## Chunks SSE observes (horodates depuis t=0)

Chaque ligne montre le delta de temps depuis le debut de la requete :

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

**Duree totale** : ~373 ms. **Nombre de chunks** : 33 (dont 1 ouverture role, 31 contenu, 1 final stop).

## Forme d'un event SSE (exemple chunk #3)

```
data: {"id": "chatcmpl-bf436b12-9e91-4bf7-a83b-dfc3ab2ea837", "model": "smollm2-135m-instruct-q4km", "created": 1784750246, "object": "chat.completion.chunk", "choices": [{"index": 0, "delta": {"content": "1"}, "logprobs": null, "finish_reason": null}]}
```

## Observations

1. **Progressivite confirmee** : les tokens arrivent token par token (ecart ~3-5 ms par token),
   jamais bufferises. La difference de timestamp entre le premier et le dernier chunk est de 127 ms
   (t+246 a t+373), avec de nombreux timestamps distincts.

2. **Forme OpenAI conforme** : `object="chat.completion.chunk"`, `choices[0].delta.content`,
   `finish_reason=null` pendant le flux, `finish_reason="stop"` sur le chunk final,
   suivi de `data: [DONE]`.

3. **Header d'ouverture** : premier chunk = `delta: {role: "assistant"}`, conforme OpenAI.

4. **Terminaison propre** : dernier event `data: [DONE]` confirme la fin du flux.

5. **Pas d'usage** dans les chunks (ecart documente, dette V1 — coherent avec `Usage(0,0,0)`
   de la voie bloquante).

## Ecarts documentees

- `usage` absent des chunks (V1 — dette explicite, coherent avec la voie bloquante).
- `logprobs: null` present dans les chunks (emit par llama.cpp-server, ignore par le relay).
- Le relay `LlamaCppGpuBackend.generate_stream()` yield uniquement `delta.content` non-vide —
  le chunk d'ouverture (`role: assistant`) est cree par le routeur, pas relay depuis llama.cpp.

## Validation de la pile complete

Le test `@pytest.mark.gpu::test_gpu_stream_yields_multiple_chunks` reproduit cette preuve
de maniere programmatique. Les tests offline (`tests/test_streaming.py`) valident le contrat
complet (175 tests verts, `uv run pytest -q -m "not gpu and not npu"`).
