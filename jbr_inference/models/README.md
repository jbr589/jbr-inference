# jbr_inference/models/ — registre modèle->backend + politiques de quantization

Registre modèle->backend (vocab fermé, WARN+écarté hors table) et politiques
de quantization.

## Registre (`registry.toml`, chargé par `registry.py`)

Chaque entrée `[[models]]` :

| champ          | type                        | rôle                                               |
|-----------------|------------------------------|------------------------------------------------------|
| `model_id`      | str                          | identifiant public, exposé par `GET /v1/models`      |
| `backend`       | `gpu \| npu \| fake`          | **vocab fermé** — hors table => WARN + entrée écartée |
| `task`          | `chat \| anonymize`           | **vocab fermé** — hors table => WARN + entrée écartée |
| `quant_policy`  | str libre, documentée ici     | régime de quantization appliqué au modèle             |
| `endpoint`      | table libre                   | paramètres spécifiques au backend (`base_url`, ...)   |

Une entrée dont `backend` ou `task` sort du vocabulaire fermé n'est **jamais**
castée en silence : elle est écartée au chargement et un `WARNING` explicite
est loggé (`jbr_inference.models.registry`), avec le `model_id` et la source du fichier —
couvert par `tests/test_registry.py`.

Le registre est la **seule** source de routage (`jbr_inference/serving/router.py`) : ajouter
une entrée `backend = "gpu"` et une entrée `backend = "npu"` fait émerger le
mode mixte, sans aucune ligne de code couplant les deux backends entre eux.

## Politiques de quantization par backend

- **GPU (llama.cpp-server, GGUF)** — quantization **Q4_K_M** par défaut pour
  un LLM 7-8B (compromis qualité/VRAM éprouvé) : poids ≈ 4.5-5 Go, tient
  confortablement dans les **12 Go VRAM** de la RTX 3060 avec le contexte.
  D'autres variantes GGUF (Q5_K_M, Q8_0) restent possibles par entrée de
  registre si la VRAM le permet ; le choix se documente au cas par cas dans
  `quant_policy` de l'entrée concernée.
- **NPU (OpenVINO)** — quantization **INT8** (voire **INT4** pour les plus
  gros encodeurs) via la conversion vers OpenVINO IR, avec des **shapes
  statiques obligatoires** (`seq_len = 128` fixe). Le NPU ne compile pas de
  shape dynamique : toute entrée est paddée/tronquée à 128 tokens en amont de
  l'inférence, jamais laissée à taille variable.
- **fake** — aucune quantization (`quant_policy = "none"`) : backend en
  mémoire, jamais un vrai modèle chargé.

Les **poids de modèles ne sont jamais committés** (`*.gguf`, `*.onnx`,
`*.xml` — cf. `.gitignore` racine) : ils sont acquis par runbook (cf. les
README des backends GPU et NPU). `registry.toml` documente déjà les entrées `gpu`/`npu`
prévues en placeholder de routage (endpoint + quant_policy), pour que le
contrat soit testable avant que ces backends n'existent réellement.
