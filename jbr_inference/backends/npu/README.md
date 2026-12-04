# jbr_inference/backends/npu/ — encodeur NER/anonymisation OpenVINO (NPU) derrière l'API commune

Adaptateur backend NPU : sert le modèle `ner-anonymizer-fr-int8` (registre
`jbr_inference/models/registry.toml`) via un service OpenVINO **portable**, proxifié en HTTP par
`OpenVinoNpuBackend` (`adapter.py`) — le protocole `Backend` (`jbr_inference/serving/backends/base.py`),
rien d'autre. Applique le verdict **GO NPU** et la couture localhost de l'étude de faisabilité
(`docs/npu/SPIKE.md`) — à lire avant toute manipulation ci-dessous.

## Architecture — 3 venvs, 2 OS, 1 code source

| Composant | Où | Deps | Rôle |
|---|---|---|---|
| `jbr_inference/serving/`, `jbr_inference/backends/npu/adapter.py`, `config.py` | WSL, venv de **BASE** (`.venv`) | `httpx` (déjà une dep de base) | Câblé par défaut dans `jbr_inference/serving/app.py` — proxifie en HTTP, jamais d'import OpenVINO. |
| `jbr_inference/backends/npu/convert_model.py` | WSL, venv dédié **`.venv-npu`** (`uv sync --extra npu`) | `optimum-intel[openvino]`, `nncf`, `torch`, `transformers`, `sentencepiece` (lourd, dev-only) | Convertit + quantifie le modèle HF -> OpenVINO IR statique. **Jamais** au runtime du service. |
| `jbr_inference/backends/npu/server.py` (+ `config.py`, `inference.py`) | **Windows natif** aujourd'hui (demain : Linux `intel_vpu`) | `openvino` + `tokenizers` **uniquement** (`pip install`, pas `uv`/pas ce repo) | Sert l'inférence réelle sur le device NPU/CPU. |

`server.py`/`config.py`/`inference.py` sont **le même fichier** exécuté sur les trois
contextes (`.venv-npu` en dry-run CPU sur WSL, venv Windows en NPU réel) — c'est ce qui
constitue la preuve de portabilité (cf. `docs/bench/proofs/npu-2026-07-21.md`), pas juste une
affirmation.

## 1. Modèle retenu et conversion (WSL, `.venv-npu`)

**Modèle** : [`Jean-Baptiste/camembert-ner`](https://huggingface.co/Jean-Baptiste/camembert-ner)
(licence MIT, CamemBERT-base ~110M paramètres) — NER français, labels `O`/`I-LOC`/`I-PER`/
`I-ORG`/`I-MISC` (schéma **IO**, sans distinction `B-`/`I-` de début d'entité : deux
entités adjacentes de même type fusionnent en une seule span dans `extract_entities`,
limite connue du modèle, pas un bug de l'implémentation).

```bash
cd /chemin/vers/jbr-inference   # racine de votre checkout
UV_PROJECT_ENVIRONMENT=.venv-npu uv sync --extra npu --python 3.12
.venv-npu/bin/python -m jbr_inference.backends.npu.convert_model --out models/weights/ner-anonymizer-fr-int8
```

Produit (poids **non committés**, gitignorés — `models/weights/`) :
`openvino_model.xml`/`.bin` (INT8, shape statique `[1, 128]`), `tokenizer.json`,
`id2label.json` (+ fichiers additionnels de `save_pretrained`, inutiles au runtime).

**Quantization retenue : INT8 poids uniquement** (`OVWeightQuantizationConfig(bits=8,
sym=True)`), PAS la quantization statique poids+activations (`OVQuantizationConfig`,
SmoothQuant) — cette dernière a levé une `RuntimeError:
Check 'convert->constant_fold(...)' failed` d'OpenVINO **2026.2.1** au `compile_model()`
d'un modèle reshape en shape statique (reproductible sur CPU, indépendante de l'ordre
reshape/quantize — testé dans les deux sens). La quantization poids-seule
compile et infère correctement en shape statique (vérifié CPU **et** NPU) et satisfait
`quant_policy = "OpenVINO INT8"` du registre, sans jeu de calibration. Si une version
OpenVINO future corrige ce bug et qu'une quantization poids+activations est souhaitée
(gain de latence potentiel), retester `OVQuantizationConfig` avant de rouvrir ce choix.

**Piège connu** : `transformers==5.0.0` casse la conversion slow->fast du
tokenizer SentencePiece Unigram de CamemBERT (`TypeError: argument 'vocab': 'str' object
cannot be converted to 'PyTuple'`) — régression amont. Épinglé `transformers>=4.46,<5`
dans `pyproject.toml` (extra `[npu]`). Nécessite aussi `sentencepiece` + `protobuf`
(non listés comme deps directes d'`optimum-intel`, mais requis à l'extraction du
vocabulaire SentencePiece — sans eux, `AutoTokenizer.from_pretrained` échoue).

## 2. Déploiement du service (Windows natif)

Le NPU n'est pas visible depuis WSL2 (aucun `/dev/accel*`) — le service tourne en
**Windows natif**, piloté depuis WSL via l'interop (`powershell.exe`). Le code source de
référence reste le checkout du dépôt côté WSL ; le déploiement Windows est une **copie**,
pas une fourche (à refaire après toute modification de `jbr_inference/backends/npu/{config,inference,
server}.py`).

### 2.1. Copier le code + le modèle vers le filesystem Windows

```bash
# Dossier de déploiement côté Windows (%USERPROFILE%\jbr-inference-npu), vu depuis WSL.
# Adaptez NPU_DEPLOY si vous le placez ailleurs.
WIN_HOME="$(wslpath "$(cmd.exe /c 'echo %USERPROFILE%' 2>/dev/null | tr -d '\r')")"
NPU_DEPLOY="$WIN_HOME/jbr-inference-npu"
mkdir -p "$NPU_DEPLOY/app/jbr_inference/backends/npu" "$NPU_DEPLOY/model"
cd /chemin/vers/jbr-inference   # racine de votre checkout
cp jbr_inference/__init__.py "$NPU_DEPLOY/app/jbr_inference/__init__.py"
cp jbr_inference/backends/__init__.py "$NPU_DEPLOY/app/jbr_inference/backends/__init__.py"
cp jbr_inference/backends/npu/{__init__,config,inference,server}.py \
   "$NPU_DEPLOY/app/jbr_inference/backends/npu/"
cp models/weights/ner-anonymizer-fr-int8/{openvino_model.xml,openvino_model.bin,tokenizer.json,id2label.json} \
   "$NPU_DEPLOY/model/"
```

Les commandes PowerShell ci-dessous désignent ce même dossier par
`$npuHome = Join-Path $env:USERPROFILE 'jbr-inference-npu'`.

### 2.2. Créer le venv Windows runtime (minimal — jamais `torch`/`transformers`)

```bash
powershell.exe -Command "\$npuHome = Join-Path \$env:USERPROFILE 'jbr-inference-npu'; py -3.13 -m venv (Join-Path \$npuHome '.venv')"
powershell.exe -Command "\$npuHome = Join-Path \$env:USERPROFILE 'jbr-inference-npu'; & (Join-Path \$npuHome '.venv\Scripts\python.exe') -m pip install --upgrade pip openvino tokenizers"
```

Un Python Windows 3.13 (lanceur `py`) doit être installé (cf. `docs/npu/SPIKE.md` §2 pour la
version éprouvée). Ce venv est **dédié au produit**, distinct du venv jetable de l'étude
de faisabilité.

### 2.3. Lancer le service (bind `0.0.0.0` — override EXPLICITE de lancement, jamais le défaut du code)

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

**Noter le PID affiché** — discipline PID stricte (arrêt ciblé uniquement, cf. §5).
Vérifier le démarrage : `cat "$NPU_DEPLOY/server.out.log"` doit
afficher `[npu-server] listening on 0.0.0.0:8090 (device=NPU, ...)`. Une exception au
`compile_model(model, "NPU")` (device absent, driver KO) apparaît dans `server.err.log`
— pas de repli silencieux vers CPU (cf. `docs/npu/SPIKE.md` §3).

**Note sécurité** (héritée du spike, non re-durcie depuis, cf. `docs/npu/SPIKE.md` §4 note
sécu) : le bind `0.0.0.0` expose le service à toute interface réseau de la machine (LAN
inclus). Sur une machine fraîche, un premier lancement peut déclencher une invite
pare-feu Windows à accepter manuellement. Durcissement recommandé (hors périmètre de
ce dépôt) : scoper une règle de pare-feu Windows au sous-réseau WSL, ou basculer en
mode réseau `mirrored` (`.wslconfig`) pour un bind loopback strict.

## 3. Couture localhost WSL -> Windows (reconduite du spike)

`localhost`/`127.0.0.1` sont **injoignables** depuis WSL en NAT (comportement confirmé
lors du déploiement, identique au spike) — le client WSL doit résoudre l'IP de la passerelle par
défaut **dynamiquement** (jamais codée en dur, réattribuée par DHCP interne WSL) :

```bash
GATEWAY_IP=$(ip route show default | awk '{print $3}')   # ou jbr_inference.backends.npu.config.resolve_wsl_gateway_ip()
curl -s http://$GATEWAY_IP:8090/health
```

Pour consommer via l'API commune (`jbr_inference/serving/app.py`, venv de BASE, sans OpenVINO) :

```bash
JBR_NPU_BASE_URL="http://$GATEWAY_IP:8090" uv run uvicorn jbr_inference.serving.app:app --host 127.0.0.1 --port 8000
curl -s http://127.0.0.1:8000/v1/anonymize -H "Content-Type: application/json" \
  -d '{"model": "ner-anonymizer-fr-int8", "text": "..."}'
```

## 4. Tests

```bash
uv run pytest -q -m "not gpu and not npu"   # hors-ligne (encodeur factice, MockTransport httpx) — CI
GATEWAY_IP=$(ip route show default | awk '{print $3}')
JBR_NPU_BASE_URL="http://$GATEWAY_IP:8090" uv run pytest -m npu   # local UNIQUEMENT, service réel requis (§2)
```

**Dry-run de portabilité (recommandé avant tout déploiement Windows)** : le même
`server.py` tourne aussi directement sur WSL/Linux avec `device=CPU`, sans passer par
l'interop — utile pour itérer vite sur la logique HTTP/inférence :

```bash
JBR_NPU_DEVICE=CPU JBR_NPU_HOST=127.0.0.1 JBR_NPU_PORT=8091 \
  JBR_NPU_MODEL_DIR=models/weights/ner-anonymizer-fr-int8 \
  .venv-npu/bin/python -m jbr_inference.backends.npu.server
```

## 5. Arrêt propre + relance (par exemple pour le bench)

```bash
# Côté Windows (service NPU) :
powershell.exe -Command "Stop-Process -Id <PID noté à l'étape 2.3>"
# Côté WSL (si jbr_inference/serving/app.py de test a été lancé en local) :
kill <PID noté au lancement d'uvicorn>
```

Discipline PID stricte des deux côtés — jamais de `pkill`/`taskkill` large (arrêt
ciblé par PID, pour ne pas tuer d'autres services de la machine).

Pour relancer plus tard (ex. bench NPU vs GPU) : le modèle est déjà converti
(§1) et déployé (§2.1/2.2) — répéter uniquement l'étape 2.3 (lancement) telle quelle. Si
`jbr_inference/backends/npu/{config,inference,server}.py` a changé depuis le dernier déploiement,
refaire d'abord §2.1 (copie du code).
