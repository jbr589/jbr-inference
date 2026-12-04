# SERVING-SERVICE — service systemd du serving jbr-inference

Runbook du service `jbr-inference-serving.service` (systemd **`--user`**) qui
sert l'API OpenAI-compatible de jbr-inference sur `http://127.0.0.1:8000`.

L'unité vit **hors dépôt**, sous `~/.config/systemd/user/`, et n'est
**documentée** qu'ici. **Le dépôt ne porte que ce runbook** — aucun fichier
`*.service` n'est committé. Dans les exemples ci-dessous, le checkout est
supposé sous `~/jbr-inference` (`%h/jbr-inference` dans l'unité, où `%h` est le
répertoire personnel résolu par systemd) : adaptez ce chemin à votre
installation.

---

## 1. Posture de garde — loopback-bind V1

Le serving écoute **`127.0.0.1:8000`** — jamais `0.0.0.0`, jamais une IP
LAN, jamais une interface publique. Ce choix n'est pas un détail
d'implémentation : il est le **garde-fou principal de la V1**. La raison :

- **Aucune authentification en V1.** Toute route `/v1/*` est librement
  accessible ; `/admin/*` est montée uniquement si
  `JBR_INFERENCE_ENABLE_ADMIN=1` et protégée par une garde `Origin`
  fail-closed (`jbr_inference/serving/origin_guard.py`), mais cette garde ne remplace pas
  une authentification réseau. Exposer le service sur `0.0.0.0` sans auth =
  n'importe quel poste du LAN peut inférer, télécharger et activer des
  modèles.
- **Usage dev/personnel, mono-poste.** Contrairement à une simple UI de
  lecture, le serving exécute des modèles, gère des téléchargements, pilote des
  backends GPU. Le loopback garantit que seul le poste qui héberge le service
  peut l'atteindre.
- **La route d'évolution est auth ≠ bind.** Quand une authentification sera
  disponible (V-next), le bind pourra s'ouvrir sur décision délibérée ; en
  attendant, `127.0.0.1` est l'invariant, documenté et non négociable.

Le port `8000` est configurable via la variable d'environnement `JBR_PORT`
(défaut `8000` si absente, cf. §2 « variantes d'unité »). Il n'est codé en dur
**nulle part dans le code applicatif** — toujours passé en argument uvicorn
sur l'unité.

---

## 2. Templates (fichiers machine-locaux, hors dépôt)

Le fichier ci-dessous est un **template à créer à la main**, une fois, sous
`~/.config/systemd/user/`. Il n'est **committé nulle part** dans ce dépôt.

### Variante A — lecture seule (sans admin — chat/models seulement)

`~/.config/systemd/user/jbr-inference-serving.service`

```ini
[Unit]
Description=jbr-inference serving — API OpenAI-compatible loopback 127.0.0.1:8000 (lecture seule)
After=default.target

[Service]
Type=simple
WorkingDirectory=%h/jbr-inference
Environment=PATH=%h/jbr-inference/.venv/bin:%h/.local/bin:/usr/local/bin:/usr/bin:/bin
ExecStart=%h/jbr-inference/.venv/bin/uvicorn jbr_inference.serving.app:app --host 127.0.0.1 --port 8000
Restart=on-failure
RestartSec=5

[Install]
WantedBy=default.target
```

Dans cette variante, **`JBR_INFERENCE_ENABLE_ADMIN` n'est pas posé** : la
factory `create_app()` ne monte pas le router `/admin/*` (comportement par
défaut — lecture seule). Seules les routes publiques sont disponibles :
`GET /v1/models`, `POST /v1/chat/completions`, `POST /v1/anonymize`.

### Variante B — pilotable (avec admin — download/switch depuis un client web local)

`~/.config/systemd/user/jbr-inference-serving.service`

```ini
[Unit]
Description=jbr-inference serving — API OpenAI-compatible loopback 127.0.0.1:8000 (admin activé)
After=default.target

[Service]
Type=simple
WorkingDirectory=%h/jbr-inference
Environment=PATH=%h/jbr-inference/.venv/bin:%h/.local/bin:/usr/local/bin:/usr/bin:/bin
Environment=JBR_INFERENCE_ENABLE_ADMIN=1
ExecStart=%h/jbr-inference/.venv/bin/uvicorn jbr_inference.serving.app:app --host 127.0.0.1 --port 8000
Restart=on-failure
RestartSec=5

[Install]
WantedBy=default.target
```

Dans cette variante, `JBR_INFERENCE_ENABLE_ADMIN=1` est posé **sur l'unité**
(pas dans le shell, pas dans `.env`, pas dans le code) : la factory monte le
router `/admin/*`, qui expose le download et le switch GPU.

**Pourquoi `JBR_INFERENCE_ENABLE_ADMIN=1` est acceptable ici.** Le point
décisif est le **bind** : un service d'administration écoutant sur `0.0.0.0`
serait atteignable depuis n'importe quel poste du LAN, et toute machine du
réseau local pourrait déclencher une exécution arbitraire.

- `jbr-inference-serving.service` écoute sur `127.0.0.1` exclusivement. Un
  client LAN n'atteint **jamais** ce port : le bind réseau est le garde-fou
  principal. La garde `Origin` fail-closed (`jbr_inference/serving/origin_guard.py`),
  vérifiée avant toute I/O sur `/admin/*`, est une **défense en profondeur** :
  elle ferme aussi les scénarios où un script local mal intentionné enverrait
  une requête admin sans passer par le navigateur. Mais la première ligne de
  défense — le loopback-bind — est structurellement plus étroite que toute
  garde HTTP.

  → **L'admin est uniquement atteignable depuis le navigateur sur l'hôte.**
  C'est l'usage attendu : une interface web locale (servie en loopback sur
  l'hôte, sur un port quelconque) pilote le serving. Aucun client LAN ne peut
  déclencher un download ou un switch.

En production (service permanent, sans usage interactif en parallèle),
**commencer par la variante A** (lecture seule). Passer à la variante B
uniquement quand une interface locale doit piloter le serving (download/switch).

**Pour changer de variante :** éditer l'unité, ajouter ou retirer la ligne
`Environment=JBR_INFERENCE_ENABLE_ADMIN=1`, puis `daemon-reload` + `restart`
(§3). Aucun autre service n'est à redémarrer — le serving est indépendant.

---

## 3. Activation

Une fois le fichier créé sous `~/.config/systemd/user/` :

```bash
systemctl --user daemon-reload
systemctl --user enable --now jbr-inference-serving
```

Vérification immédiate que le service est actif :

```bash
systemctl --user status jbr-inference-serving
```

Doit afficher `active (running)`.

---

## 4. Vérifications

### Service en écoute

```bash
# Port 8000 en écoute loopback uniquement
ss -tlnp | grep 8000
```

Doit afficher `127.0.0.1:8000` — jamais `0.0.0.0:8000`.

### API opérationnelle

```bash
# Liste des modèles (format OpenAI)
curl -s http://127.0.0.1:8000/v1/models | python3 -m json.tool
```

Doit renvoyer `{"object": "list", "data": [...]}` avec les modèles du registre
(`jbr_inference/models/registry.toml`). Tant qu'un backend GPU/NPU réel n'est pas démarré,
les modèles correspondants répondent `503 backend_unavailable` à la
complétion — comportement attendu, pas une panne.

### Logs

```bash
# 40 dernières lignes (boot + éventuelles erreurs)
journalctl --user -u jbr-inference-serving -n 40

# Suivi en temps réel
journalctl --user -u jbr-inference-serving -f
```

Lignes attendues au démarrage (variante B — admin activé) :

```
INFO:     Started server process [<pid>]
INFO:     Waiting for application startup.
INFO:jbr_inference.serving.app:jbr_inference.serving.app: router admin monté (JBR_INFERENCE_ENABLE_ADMIN=1)
INFO:     Application startup complete.
INFO:     Uvicorn running on http://127.0.0.1:8000 (Press CTRL+C to quit)
```

En variante A (lecture seule), la ligne `router admin monté` est absente et
remplacée par `router admin non monté (JBR_INFERENCE_ENABLE_ADMIN≠1)`.

### Test admin (variante B seulement)

```bash
# POST /admin/models/activate — active un modèle GPU (route réelle, nécessite ENABLE_ADMIN=1)
# Remplacez "qwen2.5-0.5b-instruct-q4km" par un model_id existant dans jbr_inference/models/registry.toml.
curl -s -X POST \
     -H "Origin: http://127.0.0.1:8000" \
     -H "Content-Type: application/json" \
     -d '{"model_id": "qwen2.5-0.5b-instruct-q4km"}' \
     http://127.0.0.1:8000/admin/models/activate | python3 -m json.tool

# Réponse attendue si le backend GPU est actif :  {"status": "ok", "model_id": "qwen2.5-0.5b-instruct-q4km"}
# Réponse attendue si le backend GPU n'est pas démarré : 404 avec code "model_not_found" ou "model_path_missing".

# Sans Origin loopback → 403 attendu (garde fail-closed)
curl -s -X POST \
     -H "Content-Type: application/json" \
     -d '{"model_id": "qwen2.5-0.5b-instruct-q4km"}' \
     http://127.0.0.1:8000/admin/models/activate
```

---

## 5. Gestion du service

### Redémarrage après mise à jour du code

```bash
# Après un git pull / git checkout dans ~/jbr-inference :
systemctl --user restart jbr-inference-serving
journalctl --user -u jbr-inference-serving -n 20
```

Si `pyproject.toml` ou `uv.lock` a changé, resynchroniser le venv de base
avant le restart :

```bash
cd ~/jbr-inference
uv sync
systemctl --user restart jbr-inference-serving
```

### Arrêt temporaire

```bash
systemctl --user stop jbr-inference-serving
```

### Désactivation définitive

```bash
systemctl --user disable --now jbr-inference-serving
```

L'unité reste sur disque sous `~/.config/systemd/user/` — réactivable via
`enable --now` sans la recréer.

---

## 6. Points à retenir

- **`WorkingDirectory` = le checkout du dépôt** (`%h/jbr-inference` dans
  l'exemple). `jbr_inference/serving/app.py` est importé depuis la racine du
  projet — uvicorn doit être lancé depuis ce répertoire (ou le paquet installé
  dans le venv) pour que le module `jbr_inference.serving.app` se résolve.
- **`Environment=PATH` met `.venv/bin` en tête.** uvicorn et Python doivent
  provenir du venv de base (`.venv/`) — c'est lui qui contient FastAPI,
  pydantic et toutes les dépendances du serving. Sans lui en tête de PATH,
  systemd résoudrait `uvicorn` depuis `/usr/bin` (ou absent), avec un
  environnement Python sans les dépendances du projet.
- **`ExecStart` pointe l'uvicorn du venv directement** (chemin absolu
  `.venv/bin/uvicorn`). Pas de `python -m uvicorn` ni de `uv run uvicorn` —
  l'interpréteur résolu est celui du venv, non ambiguïté.
- **`Type=simple`** (pas `oneshot`) : uvicorn est un serveur qui tourne en
  continu, pas une commande qui se termine — `Restart=on-failure` + `RestartSec=5`
  le redémarre après un crash sans intervention manuelle.
- **`JBR_INFERENCE_ENABLE_ADMIN` sur l'unité, pas dans le shell.** L'unité est
  la seule source de vérité pour cet opt-in. Poser la variable dans `.bashrc`
  ou un `.env` hors unité ne fonctionnerait pas (systemd ne lit ni le `.bashrc`
  ni les `.env` du projet — son environnement est isolé).
- **Le port `8000` est documenté, jamais codé en dur dans l'app.** Pour le
  changer, modifier `--port 8000` sur la ligne `ExecStart`, puis `daemon-reload`
  + `restart`. Mettre à jour aussi tout client configuré avec ce port en dur.
- **`JBR_INFERENCE_ENABLE_ADMIN` suit le vocabulaire fermé.** Seule la valeur
  exacte `"1"` active le router admin ; toute autre valeur (absent, vide, `"0"`,
  `"true"`, …) ⇒ admin non monté + `WARN` dans les logs (principe « WARN +
  écarte, jamais cast silencieux » — cf. `jbr_inference/serving/app.py`,
  `_resolve_enable_admin()`). Ce comportement est couvert par les tests
  (`tests/`).
