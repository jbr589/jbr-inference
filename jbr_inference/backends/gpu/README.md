# jbr_inference/backends/gpu/ — llama.cpp-server (CUDA) derrière l'API commune

Adaptateur backend GPU : sert le modèle `qwen2.5-7b-instruct-q4km`
(registre `jbr_inference/models/registry.toml`) via un llama.cpp-server CUDA, proxifié en
HTTP par `LlamaCppGpuBackend` (`adapter.py`) — le protocole `Backend`
(`jbr_inference/serving/backends/base.py`), rien d'autre.

## Mode d'intégration retenu : proxy HTTP vers un serveur managé en subprocess

Deux options possibles : **proxy** vers un serveur externe,
ou **embarquement** direct de `llama_cpp` dans l'adaptateur. Choix retenu :
**proxy**. Raisons :

- `LlamaCppGpuBackend` (`adapter.py`) ne dépend que de `httpx` (déjà une
  dépendance de BASE du projet) — elle s'importe donc sans erreur dans le
  venv de base (celui de `jbr_inference/serving/`, de la CI), qui n'a jamais CUDA. Un
  embarquement direct (`import llama_cpp` dans l'adaptateur) aurait forcé
  soit à installer CUDA dans le venv de base (violerait la discipline
  venvs-séparés), soit à faire un import conditionnel fragile.
- Le serveur (`llama-cpp-python[server]`, extra `[gpu]`) tourne dans le venv
  dédié `.venv-gpu`, lancé comme un **process séparé** — cohérent avec la
  discipline « un venv par backend, jamais mélangés ».
- `jbr_inference/serving/app.py` câble `LlamaCppGpuBackend()` par défaut : hors-ligne (CI,
  pas de serveur GPU démarré), `health()` renvoie `False` (connexion
  refusée) → le routeur répond 503 `backend_unavailable`, jamais une erreur
  d'import ni un crash au démarrage de l'app.

## Voie d'installation retenue : wheel CUDA prébuild (pas de toolchain CUDA locale)

`llama-cpp-python[server]` fournit un binding CUDA + son propre serveur
OpenAI-compatible (`python -m llama_cpp.server`, endpoints `/v1/chat/completions`,
`/v1/models`...). Un index de wheels prébuild (GitHub Pages du projet
`abetlen/llama-cpp-python`) évite de compiler depuis les sources (pas de
`nvcc`/toolchain CUDA installée sur cette machine — vérifié : `which nvcc` →
rien). Épinglé dans `pyproject.toml` :

```toml
[project.optional-dependencies]
gpu = ["llama-cpp-python[server]==0.3.34"]

[[tool.uv.index]]
name = "llama-cpp-python-cu125"
url = "https://abetlen.github.io/llama-cpp-python/whl/cu125"
explicit = true   # consulté UNIQUEMENT pour llama-cpp-python — jamais par `uv sync` de base/CI

[tool.uv.sources]
llama-cpp-python = { index = "llama-cpp-python-cu125" }
```

`cu125` = version CUDA la plus récente publiée par cet index à ce jour ;
forward-compatible avec le driver Windows 596.36 (CUDA runtime 13.2 annoncé
par `nvidia-smi`).

**Piège connu** : ce wheel prébuild ne bundle PAS les
bibliothèques CUDA runtime (`libcudart.so.12`, `libcublas.so.12`) — il les
charge dynamiquement, en s'attendant à les trouver sur le système (toolkit
CUDA installé nativement) ou dans `LD_LIBRARY_PATH`. Cette machine n'a pas de
toolkit CUDA système (seul `libcuda.so.1`, le driver WSL, est présent via
`/usr/lib/wsl/lib/`). Solution : installer les libs manquantes en **wheels
pip** (elles n'embarquent que les `.so`, pas de compilation) directement dans
`.venv-gpu` :

```bash
.venv-gpu/bin/pip install nvidia-cuda-runtime-cu12 nvidia-cublas-cu12
```

`jbr_inference/backends/gpu/server.py::launch()` complète automatiquement `LD_LIBRARY_PATH`
avec les répertoires `nvidia/*/lib` du venv au lancement du subprocess —
aucune manipulation manuelle requise après l'installation ci-dessus.

## 1. Créer le venv dédié + installer les deps GPU

```bash
cd /chemin/vers/jbr-inference   # racine de votre checkout
UV_PROJECT_ENVIRONMENT=.venv-gpu uv sync --extra gpu --python 3.12
.venv-gpu/bin/pip install nvidia-cuda-runtime-cu12 nvidia-cublas-cu12
```

(`UV_PROJECT_ENVIRONMENT` pilote le chemin du venv — `-p`/`--python` choisit
l'interpréteur, pas le chemin ; un extra = un venv dédié, cf. les commentaires des extras dans `pyproject.toml`.)

## 2. Acquérir le modèle (poids NON committés — gitignorés)

Modèle retenu : **Qwen2.5-7B-Instruct**, quantization **GGUF Q4_K_M**
(~4.4 Go), publié par `bartowski/Qwen2.5-7B-Instruct-GGUF` sur Hugging Face —
**licence Apache-2.0, accès public sans authentification** (vérifié par
téléchargement direct). Remplace le placeholder initial
`llama-3.1-8b-instruct-q4km` : Llama 3.1 est **gated** sur Hugging Face
(nécessite un compte + acceptation de licence + token), incompatible avec un
runbook de download simple `curl`. Qwen2.5-7B-Instruct est un remplacement
direct de même gabarit (7-8B instruct) et même politique de quantization.

```bash
mkdir -p models/weights
curl -L -C - -o models/weights/Qwen2.5-7B-Instruct-Q4_K_M.gguf \
  "https://huggingface.co/bartowski/Qwen2.5-7B-Instruct-GGUF/resolve/main/Qwen2.5-7B-Instruct-Q4_K_M.gguf"
```

Taille attendue : 4 683 074 240 octets. `-C -` permet la reprise en cas de
coupure (relancer la même commande). Checksum de la copie utilisée pour la
preuve d'exécution réelle (`docs/bench/proofs/gpu-2026-07-21.md`) :

```
sha256:65b8fcd92af6b4fefa935c625d1ac27ea29dcb6ee14589c55a8f115ceaaa1423
```

## 3. Lancer le serveur

Configuration par variables d'environnement `JBR_GPU_*` (jamais en dur — cf.
`jbr_inference/backends/gpu/config.py`) ; défauts déjà alignés sur `jbr_inference/models/registry.toml`
(port **8081**, dédié — ne collisionne pas avec un usage générique de 8080).

```bash
cd /chemin/vers/jbr-inference   # racine de votre checkout
python3 -c "
from jbr_inference.backends.gpu.config import GpuBackendConfig
from jbr_inference.backends.gpu.server import launch
proc = launch(GpuBackendConfig.from_env())
print('PID:', proc.pid)
"
```

(ou directement, équivalent manuel — `launch()` ajoute `LD_LIBRARY_PATH`
pour vous, donc à défaut de passer par lui, l'exporter à la main) :

```bash
CUDART_DIR=".venv-gpu/lib/python3.12/site-packages/nvidia/cuda_runtime/lib"
CUBLAS_DIR=".venv-gpu/lib/python3.12/site-packages/nvidia/cublas/lib"
LD_LIBRARY_PATH="$CUDART_DIR:$CUBLAS_DIR:$LD_LIBRARY_PATH" \
  .venv-gpu/bin/python -m llama_cpp.server \
  --model models/weights/Qwen2.5-7B-Instruct-Q4_K_M.gguf \
  --model_alias qwen2.5-7b-instruct-q4km \
  --host 127.0.0.1 --port 8081 \
  --n_gpu_layers -1 --n_ctx 4096
```

Attendre `INFO: Uvicorn running on http://127.0.0.1:8081` avant de tester.
**Discipline PID stricte** : noter le PID affiché, n'arrêter QUE ce process
(`kill <PID>`, ou `jbr_inference.backends.gpu.server.stop(proc)` si lancé via `launch()`) —
jamais de `pkill`/`pgrep` large (pour ne pas tuer d'autres services de la
machine).

## 4. Vérifier / consommer via l'API commune

Une fois le serveur lancé, `uvicorn jbr_inference.serving.app:app` (venv de BASE, pas
`.venv-gpu` — l'adaptateur ne dépend que de `httpx`) route
`chat/completions` sur `qwen2.5-7b-instruct-q4km` vers ce serveur :

```bash
curl -s http://127.0.0.1:8081/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model": "qwen2.5-7b-instruct-q4km", "messages": [{"role": "user", "content": "..."}]}'
```

## 5. Tests

```bash
uv run pytest -q -m "not gpu and not npu"   # hors-ligne (mocks httpx.MockTransport) — CI
uv run pytest -m gpu                         # local UNIQUEMENT, serveur réel requis (étape 3)
```

## 6. Arrêt propre + relance (par exemple pour le bench)

```bash
kill <PID noté à l'étape 3>
```

Pour relancer plus tard (ex. bench NPU vs GPU) : répéter l'étape 3
telle quelle (le modèle est déjà téléchargé, le venv déjà prêt — seule
l'étape de lancement du serveur est à refaire).
