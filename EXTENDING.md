# EXTENDING — ajouter un backend, ajouter un modèle

Ce guide part du code réel (pas d'API imaginée) : chaque commande et chaque
chemin cités ci-dessous sont vérifiés contre `jbr_inference/serving/backends/base.py`,
`jbr_inference/serving/router.py`, `jbr_inference/models/registry.py` et les adaptateurs `jbr_inference/backends/gpu/`
et `jbr_inference/backends/npu/` existants. Il complète les READMEs déjà en place
(`jbr_inference/serving/README.md`, `jbr_inference/backends/gpu/README.md`, `jbr_inference/backends/npu/README.md`,
`jbr_inference/models/README.md`) sans les dupliquer : ici, le **walkthrough** — dans quel
ordre faire quoi, avec quel fichier toucher à chaque étape.

## Vue d'ensemble : où vit quoi

```
jbr_inference/serving/backends/base.py   -> le protocole Backend (contrat neutre)
jbr_inference/serving/backends/fake.py   -> l'implémentation de référence (en mémoire, déterministe)
jbr_inference/serving/router.py          -> résout model -> ModelEntry -> Backend, ne connaît QUE le protocole
jbr_inference/serving/app.py             -> create_app() câble les backends concrets (fake/gpu/npu)
jbr_inference/models/registry.py         -> vocabulaire fermé backend/task, valide au chargement
jbr_inference/models/registry.toml       -> la source de vérité du routage modèle -> backend
jbr_inference/backends/gpu/, jbr_inference/backends/npu/ -> les adaptateurs réels, protocole Backend, zéro import croisé
```

Règle structurelle à ne jamais casser : **`jbr_inference/serving/` n'importe jamais un
backend concret**. Il ne connaît que `jbr_inference.serving.backends.base.Backend`
(`typing.Protocol`). Ajouter un backend ne doit jamais nécessiter de changer
une ligne de `jbr_inference/serving/router.py`.

---

## Recette 1 — Ajouter un backend

### Étape 1 — partir de `FakeBackend` comme patron

`jbr_inference/serving/backends/fake.py::FakeBackend` est l'implémentation de référence du
protocole : en mémoire, sans réseau, déterministe. C'est le point de départ
le plus sûr pour un nouveau backend — copiez sa structure, remplacez le corps
par vos appels réels.

Un backend réel (GPU, NPU) suit plutôt le patron **proxy HTTP** de
`jbr_inference/backends/gpu/adapter.py::LlamaCppGpuBackend` ou
`jbr_inference/backends/npu/adapter.py::OpenVinoNpuBackend` : la classe ne dépend que de
`httpx` (déjà une dépendance de base) et parle à un serveur déjà lancé dans
son propre process/venv. C'est ce choix qui permet à `jbr_inference/serving/app.py` de
câbler le backend par défaut sans coupler le venv de base à CUDA ou OpenVINO
(cf. `jbr_inference/backends/gpu/README.md` §« Mode d'intégration retenu »).

### Étape 2 — implémenter le protocole `Backend`

Le protocole est défini dans `jbr_inference/serving/backends/base.py`. Il compte **cinq
méthodes**, dont **quatre obligatoires** et une optionnelle :

```python
class Backend(Protocol):
    def health(self) -> bool: ...

    def available_models(self) -> list[str]: ...

    def generate(
        self, *, model: str, messages: list[dict[str, str]], **params: Any
    ) -> dict[str, Any]: ...

    def generate_stream(
        self, *, model: str, messages: list[dict[str, str]], **params: Any
    ) -> Iterator[str]: ...

    def run(self, *, model: str, task: str, payload: dict[str, Any]) -> dict[str, Any]: ...
```

- **`health() -> bool`** (obligatoire) — vrai si le backend est disponible.
  Ne doit **jamais lever** : `jbr_inference/serving/router.py::Router.list_models()` capture
  toute exception et retombe sur `status="unloaded"` (cf. `router.py` lignes
  70-77). Le patron proxy HTTP (`LlamaCppGpuBackend.health()`) attrape
  `httpx.HTTPError` et renvoie `False`.
- **`available_models() -> list[str]`** (obligatoire) — les `model_id` que ce
  backend peut effectivement servir *maintenant* (introspection réelle, pas
  la liste théorique du registre).
- **`generate(*, model, messages, **params) -> dict`** (obligatoire) — la voie
  bloquante de `chat`. Retourne `{"role": "assistant", "content": str}`.
  Contrat V1, appelé ssi `stream` est absent ou `False` — ne change jamais de
  forme.
- **`run(*, model, task, payload) -> dict`** (obligatoire) — les tâches
  non-chat (ex. `anonymize`). Payload et retour opaques pour le routeur,
  spécifiques à la tâche.
- **`generate_stream(*, model, messages, **params) -> Iterator[str]`**
  (**optionnelle**) — la voie streaming SSE de `chat`, yield des chunks de
  texte bruts. Un backend qui ne la supporte pas la laisse lever
  `NotImplementedError` (comportement Python par défaut d'une méthode de
  `Protocol` non implémentée, ou une implémentation explicite qui la lève) —
  `jbr_inference/serving/router.py` capture ce cas et le traduit en `BackendUnavailableError`
  (503), jamais une perte silencieuse (cf. `router.py`
  `chat_stream_from_resolved()`, bloc `except NotImplementedError`).

Toute panne réseau/backend en cours d'appel doit être traduite en
`jbr_inference.serving.backends.base.BackendUnavailableError` — c'est la seule exception
que le routeur sait mapper vers un `503 backend_unavailable` propre (jamais
un 500 nu). Voir `LlamaCppGpuBackend.generate()` pour le patron : `try/except
httpx.HTTPError` → lève `BackendUnavailableError`.

### Étape 3 — câbler le backend dans `jbr_inference/serving/app.py`

`jbr_inference/serving/app.py::create_app()` construit le dict `backends` par défaut :

```python
resolved_backends: dict[str, Backend] = (
    backends
    if backends is not None
    else {"fake": FakeBackend(), "gpu": LlamaCppGpuBackend(), "npu": OpenVinoNpuBackend()}
)
```

Ajoutez votre backend à ce dict, sous la clé qui sera aussi la valeur
`backend` de ses entrées de registre (étape 4). L'import de votre module doit
rester **inoffensif dans le venv de base** : si votre backend a des
dépendances lourdes (comme `optimum-intel`/`torch` pour NPU ou
`llama-cpp-python` pour GPU), gardez ces imports **locaux aux fonctions qui en
ont besoin**, jamais au niveau module de l'adaptateur câblé par défaut — sinon
`uv sync` (venv de base) et la CI cassent à l'import.

### Étape 4 — déclarer le backend dans le registre (vocabulaire fermé)

Le champ `backend` d'une entrée `jbr_inference/models/registry.toml` est un **vocabulaire
fermé**, validé au chargement par `jbr_inference/models/registry.py` :

```python
VALID_BACKENDS = frozenset({"gpu", "npu", "fake"})
```

C'est une constante Python, pas une valeur de config — ajouter un nouveau
backend nécessite d'**éditer cette ligne** dans `jbr_inference/models/registry.py` (et, si
la tâche servie est nouvelle, la même chose pour `VALID_TASKS`).

Comportement réel du registre si vous oubliez cette étape (ou en cas de
typo) : `_parse_entry()` (`jbr_inference/models/registry.py`) écarte silencieusement
l'entrée du registre chargé — l'entrée n'apparaît jamais dans
`ModelRegistry.list()`/`.get()` — et émet un `WARNING` explicite sur le
logger `jbr_inference.models.registry`, avec le `model_id` concerné et la source du
fichier :

```
jbr_inference.models.registry: entrée écartée (backend 'mon-backend' hors vocab fermé
['fake', 'gpu', 'npu']) : model_id='...' (source=...)
```

C'est un **WARN + écarte, jamais un cast silencieux** — le principe
appliqué uniformément dans ce dépôt. Le comportement est testé par
`tests/test_registry.py::test_invalid_backend_entry_is_warned_and_discarded`
(et son pendant `task`, `test_invalid_task_entry_is_warned_and_discarded`),
sur la fixture `tests/fixtures/registry_with_invalid_entry.toml` — un modèle
avec `backend = "quantum"` (hors table) qui disparaît du registre chargé,
tout en laissant les entrées valides intactes
(`test_valid_entry_survives_alongside_invalid_ones`).

Une fois `VALID_BACKENDS` mis à jour, ajoutez une entrée `[[models]]` dans
`jbr_inference/models/registry.toml` avec `backend = "mon-backend"` et le `task` visé —
elle devient immédiatement routable.

### Étape 5 — zéro couplage croisé, et comment il est vérifié

Un adaptateur backend ne doit **jamais** importer un autre backend. C'est
vérifié *statiquement* (parsing AST, pas juste une convention) par
`tests/test_gpu_backend.py::test_backends_gpu_never_imports_npu` : le test
parcourt l'AST de chaque fichier `.py` sous `jbr_inference/backends/gpu/` et échoue si un
`import`/`from ... import ...` référence un module dont un segment de nom est
`npu`. Si vous ajoutez un backend, envisagez un test analogue pour votre
propre répertoire.

### Étape 6 — tests à écrire

En reprenant le patron de `tests/test_gpu_backend.py`/`tests/test_npu_backend.py` :

- Le protocole en isolation (`health`, `available_models`, `generate`,
  `run`, et `generate_stream` si supporté) avec un transport `httpx` mocké
  (`httpx.MockTransport`, comme `LlamaCppGpuBackend` et `OpenVinoNpuBackend`
  le font déjà) — jamais un vrai process réseau en test hors-ligne/CI.
- Le routage bout-en-bout via `ModelRegistry` + `Router` (comme
  `test_registry_routes_gpu_model_to_gpu_backend_without_router_changes`) :
  prouve que le routeur n'a pas eu besoin d'être modifié.
- Le cas `backend_unavailable` (503) quand le serveur réel n'est pas lancé.
- Si le backend a un mode réel nécessitant du matériel/un serveur externe,
  ajoutez un marker pytest dédié dans `pyproject.toml`
  (`[tool.pytest.ini_options].markers`, cf. `gpu`/`npu` existants) et
  désélectionnez-le en CI (`-m "not gpu and not npu and not <votre-marker>"`).

---

## Recette 2 — Ajouter un modèle

### GPU (llama.cpp-server)

1. **Acquérir les poids** (GGUF), jamais committés (`.gitignore` :
   `models/weights/`, `*.gguf`). Suivre le patron de
   `jbr_inference/backends/gpu/README.md` §2 (téléchargement direct, licence vérifiée
   ungated, `sha256sum` de contrôle documenté dans le README ou un
   `docs/bench/proofs/*.md`).
2. **Déclarer l'entrée** dans `jbr_inference/models/registry.toml` :
   ```toml
   [[models]]
   model_id = "mon-modele-gguf"
   backend = "gpu"
   task = "chat"
   quant_policy = "GGUF Q4_K_M (...)"

   [models.endpoint]
   model_path = "models/weights/mon-modele.gguf"
   base_url = "http://127.0.0.1:8081"
   note = "..."
   ```
   `model_path` est le chemin résolu par `GpuLifecycleManager` pour l'endpoint
   admin `activate` (surface `/admin/*`, opt-in) — absent, l'entrée reste
   routable mais non switchable via cet endpoint (404
   `model_path_missing`).
3. **Contraintes réelles** : le serveur `llama.cpp-server` est piloté par
   `GpuBackendConfig` (`jbr_inference/backends/gpu/config.py`, préfixe d'env `JBR_GPU_*`) —
   `model_id`/`model_path`/`host`/`port`/`n_gpu_layers`/`n_ctx` s'y règlent,
   jamais en dur dans le code. La VRAM disponible borne la taille du modèle
   et le contexte (`n_ctx`) — cf. `jbr_inference/models/README.md` §« Politiques de
   quantization » pour le compromis Q4_K_M retenu sur une RTX 3060 12 Go.
4. **Tester** :
   ```bash
   UV_PROJECT_ENVIRONMENT=.venv-gpu uv sync --extra gpu --python 3.12
   uv run pytest -q -m "not gpu and not npu"   # hors-ligne, mocks httpx — CI
   uv run pytest -m gpu                         # local uniquement, serveur réel requis
   ```

### NPU (OpenVINO)

1. **Convertir + quantifier** le modèle HF vers OpenVINO IR via
   `jbr_inference/backends/npu/convert_model.py` (venv dédié `.venv-npu`, jamais au
   runtime du service) :
   ```bash
   UV_PROJECT_ENVIRONMENT=.venv-npu uv sync --extra npu --python 3.12
   .venv-npu/bin/python -m jbr_inference.backends.npu.convert_model \
     --model-id <org/modele-hf> --out models/weights/<nom>
   ```
2. **Contrainte réelle : shape statique obligatoire.** Le device NPU ne
   compile pas de shape dynamique — `convert_model.py` fige
   `seq_len` à l'export via `model.model.reshape({"input_ids": [1, seq_len],
   "attention_mask": [1, seq_len]})` (défaut `DEFAULT_SEQ_LEN = 128`,
   `--seq-len` pour changer). Toute entrée est paddée/tronquée à cette
   longueur *avant* l'inférence (`jbr_inference/backends/npu/inference.py`, fonctions
   `pad_or_truncate`/`build_attention_mask`) — jamais laissée à taille
   variable. Ce n'est pas une limitation à contourner : c'est la condition de
   compilation sur `NPU` (cf. `docs/npu/SPIKE.md`, verdict GO NPU).
3. **Quantization retenue : INT8 poids uniquement**
   (`OVWeightQuantizationConfig(bits=8, sym=True)`), pas la quantization
   poids+activations — cette dernière a cassé le `compile_model()` en shape
   statique sur OpenVINO 2026.2.1 (`jbr_inference/backends/npu/README.md` §1, détail du
   bug reproductible). Si vous ajoutez un modèle, partez de ce même
   régime tant que le bug amont n'est pas corrigé.
4. **Déclarer l'entrée** dans `jbr_inference/models/registry.toml` avec `backend = "npu"`,
   `task = "anonymize"` (ou une nouvelle `task` si le modèle sert autre chose
   — auquel cas, ajoutez-la d'abord à `VALID_TASKS` dans `jbr_inference/models/registry.py`,
   même mécanique WARN+écarte que pour `backend`, cf. Recette 1 étape 4).
5. **Contrainte device** : `NpuBackendConfig.device` (préfixe d'env
   `JBR_NPU_*`) est aussi un vocabulaire fermé `{"NPU", "CPU"}`
   (`jbr_inference/backends/npu/config.py::VALID_DEVICES`) — toute autre valeur est WARN +
   repli sur `"NPU"` (le défaut), jamais propagée telle quelle à
   `openvino.Core().compile_model()`.
6. **Tester** — patron des tests purs (pas de service requis) dans
   `tests/test_npu_backend.py` : `pad_or_truncate`, `build_attention_mask`,
   `extract_entities` (fusion d'entités adjacentes de même label — limite
   connue du schéma IO du NER, pas un bug), puis :
   ```bash
   uv run pytest -q -m "not gpu and not npu"   # hors-ligne (encodeur factice, MockTransport) — CI
   GATEWAY_IP=$(ip route show default | awk '{print $3}')
   JBR_NPU_BASE_URL="http://$GATEWAY_IP:8090" uv run pytest -m npu   # local uniquement, service réel requis
   ```

---

## Checklist avant merge

- [ ] Le nouveau backend implémente les 4 méthodes obligatoires du protocole
      (+ `generate_stream` si le streaming est pertinent).
- [ ] `jbr_inference/serving/router.py` n'a pas été modifié pour ajouter le backend (si
      c'est le cas, quelque chose a fuité hors du protocole).
- [ ] `VALID_BACKENDS`/`VALID_TASKS` (`jbr_inference/models/registry.py`) mis à jour si
      nécessaire, avec le test `WARN + écarte` correspondant.
- [ ] Aucun import croisé vers un autre backend (vérifié par un test AST,
      cf. `test_backends_gpu_never_imports_npu`).
- [ ] Tests hors-ligne (mocks) passent en CI ; tests marqués
      `gpu`/`npu`/`<nouveau-marker>` désélectionnés par défaut.
- [ ] Import du module câblé par défaut dans `jbr_inference/serving/app.py` reste possible
      depuis le venv de base (pas de dépendance lourde au niveau module).
