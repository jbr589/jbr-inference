# jbr_inference/serving/ — contrat commun (API OpenAI-compatible + routeur + backend fake)

Ossature dont **tous** les backends dépendent (GPU, NPU) — la clé de voûte du
projet.

- `app.py` — factory ASGI FastAPI (`create_app()`), câble le routeur sur
  l'API OpenAI-compatible. `app` (module-level) = instance réelle
  (`uvicorn jbr_inference.serving.app:app`).
- `schemas.py` — schémas pydantic des requêtes/réponses.
- `router.py` — résout `model` -> entrée de registre (`jbr_inference/models/registry.py`)
  -> backend, dispatche, traduit les erreurs (jamais de 500 nu). Ne connaît
  que le protocole `Backend` — jamais un backend concret.
- `errors.py` — `ServingError` (enveloppe proche du format d'erreur OpenAI)
  + les 3 erreurs documentées : modèle inconnu (404 `model_not_found`), tâche
  incompatible (400 `task_not_supported`), backend indisponible
  (503 `backend_unavailable`).
- `jbr_inference/serving/backends/base.py` — protocole `Backend` (`typing.Protocol`) que GPU/NPU/
  fake implémentent chacun, sans jamais s'importer entre eux.
- `jbr_inference/serving/backends/fake.py` — backend déterministe en mémoire, actif en tests/CI ;
  `set_available(False)` simule une indisponibilité.

## API

- `GET /v1/models` — liste les modèles valides du registre (format OpenAI
  `{"object": "list", "data": [{"id", "object": "model", "owned_by"}]}` —
  `owned_by` porte ici le backend qui sert le modèle, écart documenté).
- `POST /v1/chat/completions` — chat (forme OpenAI : `model`, `messages[]` en
  entrée ; `choices[0].message`, `usage` en sortie). Routé vers le backend du
  modèle demandé.
- `POST /v1/anonymize` — endpoint dédié (hors périmètre du schéma OpenAI) pour
  la tâche encodeur NER/anonymisation du backend NPU :
  `{model, text}` -> `{model, entities: [{text, label, start, end}], anonymized_text}`.

## Erreurs

Toute défaillance renvoie une enveloppe `{"error": {"message", "type", "code"}}`
et un statut HTTP explicite — jamais un 500 nu :

| cas                                   | status | `code`               |
|----------------------------------------|--------|-----------------------|
| modèle absent du registre               | 404    | `model_not_found`     |
| modèle enregistré pour une autre tâche  | 400    | `task_not_supported`  |
| backend non câblé ou `health()` faux    | 503    | `backend_unavailable` |

## Backends câblés par défaut

`create_app()` sans argument câble `{"fake": FakeBackend(), "gpu": ..., "npu": ...}`
(les adaptateurs GPU/NPU sont de simples proxys HTTP). Les modèles
`backend = "gpu"` / `"npu"` du registre par défaut restent **routables** (visibles
dans `/v1/models`) mais répondent 503 `backend_unavailable` tant qu'aucun serveur
réel n'est lancé derrière l'adaptateur — comportement attendu du contrat, pas une
panne.

## Déploiement en service durable

Pour installer le serving comme service systemd **`--user`** (loopback
`127.0.0.1:8000`, opt-in admin via `JBR_INFERENCE_ENABLE_ADMIN=1`) :

→ **[../../docs/SERVING-SERVICE.md](../../docs/SERVING-SERVICE.md)**
