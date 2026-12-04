# jbr_inference/bench/ — harnais commun de comparaison NPU vs GPU

Harnais de mesure **commun** (latence, débit, qualité) qui exerce **les deux backends
réels via l'API commune** (`jbr_inference/serving/app.py`) — jamais les services backend
directement. C'est la preuve que le routage `registre -> routeur -> adaptateur`
fonctionne pour les deux backends dans le **même** process serving, pas seulement pris
séparément (cf. `docs/bench/proofs/gpu-2026-07-21.md` et `docs/bench/proofs/npu-2026-07-21.md`
pour les preuves d'exécution réelle par backend).

- `runner.py` — module + CLI (`python -m jbr_inference.bench.runner`). Fonctions **pures**
  (`percentiles`, `approx_token_count`, `summarize`, `render_markdown`) testables
  hors-ligne ; I/O réseau/disque isolée dans `run_chat_bench`/`run_anonymize_bench`/
  `write_report`/`main`.
- `docs/bench/results/` — rapports comparatifs committés (`<date>.md` + `.json`), la
  preuve d'exécution réelle du harnais (hors du paquet installé).
- `docs/bench/proofs/` — preuves d'exécution réelle par backend (hors du paquet installé).

## Méthodologie

Une requête HTTP par échantillon **fictif**, latence chronométrée en wall-clock côté
client, contre l'API commune (`POST /v1/chat/completions` pour la cible GPU,
`POST /v1/anonymize` pour la cible NPU).

**Commun par la forme, pas par le workload** : GPU et NPU exercent des **tâches
différentes** (LLM génératif `chat` vs encodeur `anonymize`) — le harnais est commun
par sa méthodologie et son format de capture (latence p50/p95, débit, vérification de
qualité, sorties brutes), **pas** par un workload identique. Les débits ne sont donc
**pas** comparables terme à terme : tokens/s (GPU) et requêtes/s (NPU) mesurent des
choses différentes. Une comparaison **même-modèle cross-device** est explicitement
notée **V-next**.

- **Latence** : p50/p95 (nearest-rank, pas d'interpolation) sur les requêtes réussies.
- **Débit** :
  - GPU (`chat`) : `throughput_tokens_per_s_approx` — **estimation** (~4
    caractères/token, PAS un vrai tokenizer). L'API commune renvoie `usage` à zéro
    aujourd'hui (`jbr_inference/serving/router.py`, commentaire « comptage de tokens réel hors
    périmètre du fake/contrat » — jamais branché sur les backends réels) : le harnais tape l'API commune, pas directement le serveur
    llama.cpp, donc n'a pas accès au vrai compte de tokens du tokenizer GPU. La seule
    mesure tokens/s **exacte** (vrai tokenizer, port 8081 direct) reste celle déjà
    capturée dans `docs/bench/proofs/gpu-2026-07-21.md` (**~30 tok/s réels**) — ce rapport
    la référence, il ne la remplace pas.
  - NPU (`anonymize`) : `throughput_requests_per_s` — débit réel (pas d'estimation
    nécessaire, la tâche n'a pas de notion de token de sortie).
- **Qualité** :
  - LLM : réponse à un prompt à réponse connue (ex. capitale d'un pays, calcul
    simple) — PASS si une sous-chaîne attendue apparaît dans la réponse.
  - Encodeur : les entités fictives attendues (nom de personne, ville) sont bien
    détectées dans `entities[].text` — PASS si chaque sous-chaîne attendue est
    retrouvée, **indépendamment du label exact** (le vocabulaire de labels diffère
    entre le schéma IO du modèle réel — `I-PER`/`I-LOC`/`I-ORG`/`I-MISC` — et
    l'heuristique du backend fake — `FAKE_PII`).
- **Données de bench** : prompts et textes NER **entièrement fictifs**, publics,
  génériques (`DEFAULT_CHAT_SAMPLES`/`DEFAULT_ANONYMIZE_SAMPLES` dans `runner.py`) —
  jamais une donnée réelle.
- **Dégradation propre** : une cible indisponible (503 `backend_unavailable`, ou
  panne réseau bas niveau) est capturée comme un résultat `status="unavailable"`,
  jamais une exception qui interrompt le harnais ni fait échouer les autres cibles.

## Procédure de lancement (bench réel, local uniquement)

Nécessite les **deux** backends réels déjà installés (cf. `jbr_inference/backends/gpu/README.md`,
`jbr_inference/backends/npu/README.md`) — le bench réutilise le modèle déjà téléchargé/converti et
le venv déjà prêt, seules les étapes de **lancement** sont à refaire.

### 1. Lancer le backend GPU (WSL, `.venv-gpu`)

```bash
cd /chemin/vers/jbr-inference   # racine de votre checkout
python3 -c "
from jbr_inference.backends.gpu.config import GpuBackendConfig
from jbr_inference.backends.gpu.server import launch
proc = launch(GpuBackendConfig.from_env())
print('PID GPU:', proc.pid)
"
```

Attendre `INFO: Uvicorn running on http://127.0.0.1:8081` (cf.
`jbr_inference/backends/gpu/README.md` §3). **Noter le PID.**

### 2. Lancer le service NPU (Windows natif, via l'interop depuis WSL)

Suivre `jbr_inference/backends/npu/README.md` §2.3 (déploiement déjà en place, seule la commande
`Start-Process` est à rejouer) :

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

**Noter le PID.** Résoudre l'IP de la passerelle WSL (couture localhost, cf.
`jbr_inference/backends/npu/README.md` §3) :

```bash
GATEWAY_IP=$(ip route show default | awk '{print $3}')
curl -s http://$GATEWAY_IP:8090/health   # {"status": "ok", "device": "NPU", ...}
```

### 3. Lancer l'API commune (venv de BASE — sert les DEUX backends à la fois)

```bash
cd /chemin/vers/jbr-inference   # racine de votre checkout
JBR_NPU_BASE_URL="http://$GATEWAY_IP:8090" uv run uvicorn jbr_inference.serving.app:app --host 127.0.0.1 --port 8000 &
echo "PID serving: $!"
```

`jbr_inference/serving/app.py::create_app()` câble `gpu` (config par défaut, port 8081) et `npu`
(`JBR_NPU_BASE_URL` ci-dessus) dans le **même** process — un seul `base_url` pour le
harnais, les deux cibles routées par le registre (`jbr_inference/models/registry.toml`).

### 4. Lancer le bench

```bash
uv run python -m jbr_inference.bench.runner --targets gpu npu --base-url http://127.0.0.1:8000
```

Écrit `docs/bench/results/<date UTC>.md` + `.json`. Options : `--targets fake` (contre le
backend fake, sans rien lancer côté GPU/NPU) ; `--out-dir` ; `--date` (défaut : date
UTC du jour) ; `--timeout-s`.

### 5. Arrêt propre

Discipline PID stricte — jamais `pkill`/`taskkill` large (arrêt ciblé par PID, pour ne
pas tuer d'autres services de la machine) :

```bash
kill <PID serving>
kill <PID GPU>
powershell.exe -Command "Stop-Process -Id <PID NPU>"
```

## Tests

```bash
uv run pytest -q -m "not gpu and not npu"   # tests/test_bench_runner.py — hors-ligne, contre le fake
```

Le harnais n'a **aucun** test `@pytest.mark.gpu`/`@pytest.mark.npu` dédié : il ne fait
qu'appeler l'API commune, déjà couverte par ces marqueurs côté
`tests/test_gpu_backend.py`/`tests/test_npu_backend.py`. La preuve d'exécution réelle
du harnais lui-même est le **rapport committé** (`docs/bench/results/`), pas un test
pytest local supplémentaire.
