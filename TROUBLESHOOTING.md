# TROUBLESHOOTING

Symptômes courants, classés par domaine, chacun avec un diagnostic vérifiable
et la solution réelle appliquée dans ce dépôt. N'entre ici que ce qui est
étayé par le code ou une doc déjà en place (READMEs, `docs/SERVING-SERVICE.md`,
`docs/npu/SPIKE.md`) — pas de supposition.

## Sommaire

- [Venv / dépendances](#venv--dépendances)
- [GPU (CUDA / llama.cpp-server)](#gpu-cuda--llamacpp-server)
- [NPU (OpenVINO)](#npu-openvino)
- [Serving / API](#serving--api)
- [Ports occupés / bind](#ports-occupés--bind)

---

## Venv / dépendances

### `ModuleNotFoundError: No module named 'llama_cpp'` (ou `openvino`, `optimum`, `torch`) en lançant le serving

**Diagnostic.** Le venv de base (`.venv/`, `uv sync` sans extra) ne contient
volontairement **aucune** dépendance GPU (CUDA) ni NPU (OpenVINO) — cf.
`pyproject.toml` §« Dépendances de BASE ». `jbr_inference/serving/app.py` câble par défaut
`LlamaCppGpuBackend()` et `OpenVinoNpuBackend()`, mais ces deux classes ne
dépendent que de `httpx` (déjà une dépendance de base) : elles s'importent
sans erreur même sans CUDA/OpenVINO installés. Si vous obtenez cette erreur,
c'est qu'un autre point du code importe directement `llama_cpp` ou
`openvino`/`optimum` au niveau module (ex. vous avez lancé
`jbr_inference/backends/npu/convert_model.py` ou `jbr_inference/backends/npu/server.py` depuis le
mauvais venv).

**Solution.** Vérifiez quel venv est actif et lancez la bonne commande dans
le bon venv :

| Module lancé | Venv requis | Commande de création |
|---|---|---|
| `uvicorn jbr_inference.serving.app:app` | `.venv` (base) | `uv sync` |
| `jbr_inference.backends.gpu.server` (lancement réel llama.cpp-server) | `.venv-gpu` | `UV_PROJECT_ENVIRONMENT=.venv-gpu uv sync --extra gpu --python 3.12` |
| `jbr_inference.backends.npu.convert_model` | `.venv-npu` | `UV_PROJECT_ENVIRONMENT=.venv-npu uv sync --extra npu --python 3.12` |
| `jbr_inference.backends.npu.server` en dry-run CPU sur WSL | `.venv-npu` | idem ci-dessus |

Ne jamais lancer `uv sync --extra all` pour servir un backend réel — c'est
réservé au lint/typecheck transverse (un extra = un venv dédié, jamais mélangés ; cf. les
commentaires des extras dans `pyproject.toml`).

### `uv sync` semble ignorer `--extra gpu`/`--extra npu` ou écrase `.venv/`

**Diagnostic.** `-p`/`--python` choisit l'**interpréteur**, jamais le chemin
du venv. Sans `UV_PROJECT_ENVIRONMENT`, `uv sync --extra gpu` installe
l'extra GPU dans `.venv/` (le venv de base), au lieu de créer `.venv-gpu/` —
mélange interdit par la discipline venvs-séparés (piège déjà rencontré une fois ;
cf. `jbr_inference/backends/gpu/README.md` §1).

**Solution.** Toujours poser `UV_PROJECT_ENVIRONMENT` explicitement pour un
extra :

```bash
UV_PROJECT_ENVIRONMENT=.venv-gpu uv sync --extra gpu --python 3.12
UV_PROJECT_ENVIRONMENT=.venv-npu uv sync --extra npu --python 3.12
```

### `uv sync --extra npu` refuse de résoudre `transformers`

**Diagnostic.** Conflit de contraintes documenté et assumé, pas une erreur
d'usage : `optimum-intel` (dernière version publiée) déclare
`transformers<5.1` dans ses propres métadonnées, alors que
`transformers==5.0.0` casse la conversion du tokenizer SentencePiece de
CamemBERT (`TypeError: argument 'vocab': 'str' object cannot be converted to
'PyTuple'`). `pyproject.toml` épingle donc `transformers>=4.46,<5` dans
l'extra `[npu]` — voir le commentaire détaillé dans `pyproject.toml` juste
au-dessus de la dépendance `transformers`.

**Solution.** Ne pas tenter de forcer une version `>=5` sans revalider toute
la chaîne (export + quantization + compile + inférence) — le README documente
que `transformers==5.5.0` fonctionne à l'identique de `4.57.6` mais reste
bloqué par la contrainte dure d'`optimum-intel`. Réévaluer uniquement quand
une version d'`optimum-intel` relève ce plafond.

### `AutoTokenizer.from_pretrained` échoue pendant `convert_model.py`

**Diagnostic.** Il manque `sentencepiece` et/ou `protobuf` dans le venv
`.venv-npu` — ces paquets sont requis pour extraire le vocabulaire
SentencePiece du tokenizer CamemBERT mais ne sont pas des dépendances
directes d'`optimum-intel`.

**Solution.** Ils sont déjà listés dans l'extra `[npu]` de `pyproject.toml`
(`sentencepiece>=0.2`, `protobuf>=5.28`) — vérifier que `uv sync --extra npu`
a bien été relancé après un pull récent, et que c'est bien `.venv-npu` qui
est actif (`which python` doit pointer dessus).

---

## GPU (CUDA / llama.cpp-server)

### Le serveur `llama.cpp-server` crash au démarrage avec une erreur de chargement de bibliothèque CUDA (`libcudart.so.12`, `libcublas.so.12` introuvable)

**Diagnostic.** Le wheel prébuild `llama-cpp-python[server]==0.3.34`
(installé via l'index tiers `llama-cpp-python-cu125`) ne **bundle pas** les
bibliothèques CUDA runtime — il s'attend à les trouver via un toolkit CUDA
système ou `LD_LIBRARY_PATH`. Sur une machine sans toolkit CUDA natif (seul
`libcuda.so.1`, le driver WSL, présent sous `/usr/lib/wsl/lib/`), le
chargement échoue.

**Solution.** Installer les libs manquantes en wheels pip (pas de
compilation, juste des `.so`) directement dans `.venv-gpu` :

```bash
.venv-gpu/bin/pip install nvidia-cuda-runtime-cu12 nvidia-cublas-cu12
```

Si vous lancez le serveur via `jbr_inference.backends.gpu.server.launch()`, `LD_LIBRARY_PATH`
est complété automatiquement avec les répertoires `nvidia/*/lib` du venv
(`_cuda_ld_library_path`, `jbr_inference/backends/gpu/server.py`) — aucune manipulation
manuelle nécessaire *après* l'installation ci-dessus. Si vous lancez la
commande `python -m llama_cpp.server` à la main (sans passer par `launch()`),
il faut exporter `LD_LIBRARY_PATH` vous-même (cf. commande complète dans
`jbr_inference/backends/gpu/README.md` §3).

### `health()` du backend GPU renvoie toujours `False` / les requêtes `chat` sur un modèle GPU répondent `503 backend_unavailable`

**Diagnostic.** C'est le comportement **attendu**, pas une panne, tant que
le serveur `llama.cpp-server` n'a pas été lancé séparément (`jbr_inference/serving/app.py`
câble `LlamaCppGpuBackend()` par défaut, mais celui-ci ne fait que proxifier
en HTTP — il ne démarre rien lui-même). `Router._resolve()`
(`jbr_inference/serving/router.py`) vérifie `backend.health()` avant de dispatcher et lève
`backend_unavailable` (503) si le serveur n'est pas joignable.

**Solution.** Lancer le serveur GPU réel (`jbr_inference/backends/gpu/README.md` §3) avant
d'appeler `/v1/chat/completions` sur un modèle `backend = "gpu"`. En CI et
hors-ligne, ce 503 est le comportement correct — les tests hors-ligne
utilisent le backend `fake`, jamais un backend réel.

---

## NPU (OpenVINO)

### `compile_model()` échoue avec `RuntimeError: Check 'convert->constant_fold(...)' failed`

**Diagnostic.** Bug connu d'OpenVINO **2026.2.1** avec la quantization
statique poids+activations (`OVQuantizationConfig`, SmoothQuant) sur un
modèle reshapé en shape statique — reproductible, indépendant de
l'ordre reshape/quantize (`jbr_inference/backends/npu/README.md` §1).

**Solution.** `jbr_inference/backends/npu/convert_model.py` utilise déjà la quantization
**poids uniquement** (`OVWeightQuantizationConfig(bits=8, sym=True)`), qui
compile et infère correctement en shape statique — vérifié CPU et NPU. Ne
pas repasser à `OVQuantizationConfig` tant qu'une version OpenVINO future
n'a pas corrigé ce bug.

### Le modèle NPU répond correctement pour de courtes entrées mais tronque/rejette les longues

**Diagnostic.** Le modèle NPU est exporté avec une **shape statique**
(`seq_len=128` par défaut, `jbr_inference/backends/npu/convert_model.py`) — le device NPU
ne compile pas de shape dynamique. Toute entrée plus longue que `seq_len`
est **tronquée**, toute entrée plus courte est **paddée** — ce n'est pas un
bug, c'est la contrainte de compilation documentée (`docs/npu/SPIKE.md`, verdict GO
NPU).

**Solution.** Ce n'est pas contournable sans reconvertir le modèle avec un
`seq_len` plus grand (`--seq-len` de `convert_model.py`) — attention, cela
augmente le temps de compilation et la mémoire NPU. Si le cas d'usage exige
des séquences très variables, envisager le chunking en amont plutôt qu'un
`seq_len` démesuré.

### Le service NPU (Windows natif) démarre mais bascule silencieusement sur CPU

**Diagnostic.** Ce n'est **pas** le comportement du code : une exception au
`compile_model(model, "NPU")` (device absent, driver KO) est écrite dans
`server.err.log`, sans repli silencieux vers CPU (`docs/npu/SPIKE.md` §3,
`jbr_inference/backends/npu/README.md` §2.3). Si vous observez un repli silencieux, c'est
que `JBR_NPU_DEVICE` a été positionné à `"CPU"` explicitement — vérifiez la
variable d'environnement du process, pas le comportement par défaut.

**Solution.** Vérifier `server.err.log` côté Windows pour une exception au
`compile_model`. Vérifier aussi la valeur de `JBR_NPU_DEVICE` : c'est un
vocabulaire fermé `{"NPU", "CPU"}` (`jbr_inference/backends/npu/config.py::VALID_DEVICES`)
— toute valeur hors table (typo `"npu"` minuscule, `"GPU"`, ...) déclenche un
`WARNING` et un repli sur le défaut `"NPU"` (jamais silencieux, jamais
propagé tel quel à OpenVINO) :

```
jbr_inference.backends.npu.config: JBR_NPU_DEVICE='...' hors vocabulaire fermé
['CPU', 'NPU'] — repli sur 'NPU'
```

### Le client WSL ne joint pas le service NPU sur `localhost`/`127.0.0.1`

**Diagnostic.** Comportement confirmé du NAT WSL2 : `localhost`/`127.0.0.1`
sont **injoignables** depuis WSL vers un service Windows natif. Le service
doit être lancé avec `JBR_NPU_HOST=0.0.0.0` côté Windows, et le client WSL
doit résoudre l'IP de la passerelle par défaut **dynamiquement** (réattribuée
par DHCP interne WSL, jamais codée en dur).

**Solution.**

```bash
GATEWAY_IP=$(ip route show default | awk '{print $3}')   # ou jbr_inference.backends.npu.config.resolve_wsl_gateway_ip()
curl -s http://$GATEWAY_IP:8090/health
JBR_NPU_BASE_URL="http://$GATEWAY_IP:8090" uv run uvicorn jbr_inference.serving.app:app --host 127.0.0.1 --port 8000
```

Voir `jbr_inference/backends/npu/README.md` §3 pour le détail complet.

---

## Serving / API

### Toutes les requêtes `/admin/*` renvoient `403 origin_not_allowed`

**Diagnostic.** La garde Origin (`jbr_inference/serving/origin_guard.py`) est
**fail-closed** : une requête sans en-tête `Origin`, ou avec une `Origin`
non-loopback, est refusée systématiquement — même en local, un `curl` sans
`-H "Origin: ..."` échoue par construction.

**Solution.** Ajouter l'en-tête `Origin` loopback explicitement :

```bash
curl -s -X POST -H "Origin: http://127.0.0.1:8000" -H "Content-Type: application/json" \
  -d '{"model_id": "..."}' http://127.0.0.1:8000/admin/models/activate
```

Vérifier aussi que le router admin est bien monté :
`JBR_INFERENCE_ENABLE_ADMIN` doit valoir exactement `"1"` (vocabulaire
fermé) — voir l'entrée suivante.

### Le router admin ne se monte pas alors que `JBR_INFERENCE_ENABLE_ADMIN` semble positionné

**Diagnostic.** `_resolve_enable_admin()` (`jbr_inference/serving/app.py`) n'accepte
**qu'une seule valeur exacte** : `"1"`. Toute autre valeur — absente, vide,
`"0"`, `"true"`, `"True"`, `"yes"` — est traitée comme `False`, avec un
`WARNING` explicite si la valeur est non vide et différente de `"1"` :

```
JBR_INFERENCE_ENABLE_ADMIN='true' est hors vocab fermé (seule "1" active
l'admin) — router admin NON monté.
```

**Solution.** Poser `JBR_INFERENCE_ENABLE_ADMIN=1` (le chiffre `1`, pas le
mot `true`). Si lancé via systemd, la variable doit être sur l'unité
(`Environment=JBR_INFERENCE_ENABLE_ADMIN=1`), jamais dans `.bashrc` ou un
`.env` du projet (systemd ne les lit pas) — cf. `docs/SERVING-SERVICE.md`
§6.

### Une requête `chat/completions` renvoie `500 internal_error` au lieu d'un code attendu

**Diagnostic.** `jbr_inference/serving/app.py` a un handler catch-all
(`_unhandled_exception_handler`) qui garantit qu'aucune exception ne quitte
l'app sans l'enveloppe `{"error": {...}}` — mais un `500 internal_error`
signale que l'exception n'était **pas** une `ServingError` anticipée
(`model_not_found`/`task_not_supported`/`backend_unavailable`). C'est un
signal de défense en profondeur, pas un cas nominal : un backend a levé une
exception brute (ex. `httpx.ConnectError`) au lieu de la traduire en
`BackendUnavailableError`.

**Solution.** Si l'erreur vient d'un backend que vous développez, vérifiez
qu'il traduit bien toute panne réseau en
`jbr_inference.serving.backends.base.BackendUnavailableError` (cf. EXTENDING.md, Recette 1
étape 2) plutôt que de laisser fuiter l'exception native de son client HTTP.

---

## Ports occupés / bind

### `uvicorn` refuse de démarrer : `[Errno 98] Address already in use` sur le port 8000

**Diagnostic.** Un autre process écoute déjà sur `127.0.0.1:8000` — souvent
une instance précédente du serving non arrêtée proprement (discipline PID
stricte attendue, cf. `jbr_inference/backends/gpu/README.md`/`jbr_inference/backends/npu/README.md`
§« Discipline PID stricte »).

**Solution.**

```bash
ss -tlnp | grep 8000
```

Identifier le PID en écoute et l'arrêter **ciblé** (`kill <PID>`) — jamais de
`pkill`/`pgrep` large : ce port peut être partagé avec un service durable
(`docs/SERVING-SERVICE.md`) ou coexister avec d'autres services locaux
(ne jamais tuer un process par nom). Pour changer le port du serving,
`--port <autre>` sur la commande `uvicorn` (jamais codé en dur dans l'app).

### `jbr_inference.bench.runner` ou un backend réel semble se connecter au mauvais serveur

**Diagnostic.** Les ports par défaut sont fixés et documentés — un décalage
signale généralement une variable d'environnement oubliée ou une commande
copiée d'un autre contexte :

| Service | Port par défaut | Variable de config |
|---|---|---|
| `jbr_inference.serving.app:app` (API OpenAI-compatible) | 8000 | argument `--port` d'uvicorn (pas de variable dédiée dans le code applicatif) |
| `llama.cpp-server` (GPU) | 8081 | `JBR_GPU_PORT`/`JBR_GPU_BASE_URL` (`jbr_inference/backends/gpu/config.py`) |
| service OpenVINO (NPU) | 8090 | `JBR_NPU_PORT`/`JBR_NPU_BASE_URL` (`jbr_inference/backends/npu/config.py`) |

**Solution.** Vérifier `ss -tlnp | grep <port>` pour confirmer quel process
écoute réellement à cet endroit, et croiser avec `jbr_inference/models/registry.toml`
(`[models.endpoint].base_url`) qui documente les URLs attendues par entrée.

### Bind `0.0.0.0` du service NPU expose le port au LAN

**Diagnostic.** C'est un choix **explicite et documenté**, pas un défaut :
le bind `0.0.0.0` côté Windows est nécessaire à la couture WSL→Windows
(`localhost` injoignable en NAT WSL2, cf. section NPU ci-dessus). Le défaut
de `NpuBackendConfig` reste `127.0.0.1` (`jbr_inference/backends/npu/config.py`) — c'est
la commande de *lancement* documentée qui pose `JBR_NPU_HOST=0.0.0.0`
explicitement.

**Solution.** Accepter le risque documenté (machine dev/personnelle,
invite pare-feu Windows au premier lancement) ou durcir en scopant une règle
de pare-feu Windows au sous-réseau WSL, ou en basculant en mode réseau
`mirrored` (`.wslconfig`) pour un bind loopback strict — cf.
`jbr_inference/backends/npu/README.md` §2.3, note sécurité. Le serving lui-même
(`jbr_inference/serving/app.py`) reste, lui, strictement loopback `127.0.0.1` — jamais
`0.0.0.0` (cf. `docs/SERVING-SERVICE.md` §1, garde-fou V1 non négociable).
