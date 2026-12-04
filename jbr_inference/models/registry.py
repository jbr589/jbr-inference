"""Registre modèle->backend.

Source unique du routage (`jbr_inference/serving/router.py`) : le mode mixte (plusieurs
backends actifs) émerge d'ici, jamais d'un couplage codé entre `jbr_inference/backends/gpu/`
et `jbr_inference/backends/npu/`.

Vocabulaire fermé :
`backend` et `task` sont validés au chargement. Une valeur hors table n'est
**jamais** castée en silence : l'entrée est **écartée** et un `WARNING` est
émis sur le logger du module.

Téléchargement :
`append_or_update_entry()` ajoute ou met à jour une entrée dans le TOML par
écriture atomique (fichier temporaire voisin + rename). Réutilise les mêmes
gardes vocab fermé (WARN+écarte) avant toute écriture.
"""

import logging
import os
import tempfile
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

#: Vocabulaire fermé du champ `backend`. Toute valeur hors de cet ensemble fait
#: écarter l'entrée (WARN) au lieu d'être castée/propagée.
VALID_BACKENDS = frozenset({"gpu", "npu", "fake"})

#: Vocabulaire fermé du champ `task`. Idem : hors table => WARN + entrée écartée.
VALID_TASKS = frozenset({"chat", "anonymize"})

#: Registre par défaut, livré avec le paquet.
DEFAULT_REGISTRY_PATH = Path(__file__).parent / "registry.toml"


@dataclass(frozen=True)
class ModelEntry:
    """Une entrée validée du registre modèle->backend."""

    model_id: str
    backend: str
    task: str
    quant_policy: str
    endpoint: dict[str, Any]


class ModelRegistry:
    """Registre modèle->backend chargé et validé — la seule source du routage."""

    def __init__(self, entries: list[ModelEntry]) -> None:
        self._entries: dict[str, ModelEntry] = {entry.model_id: entry for entry in entries}

    @classmethod
    def load(cls, path: Path | str = DEFAULT_REGISTRY_PATH) -> "ModelRegistry":
        """Charge et valide le registre TOML à `path` (défaut :
        `jbr_inference/models/registry.toml`)."""
        resolved = Path(path)
        with resolved.open("rb") as handle:
            raw = tomllib.load(handle)
        entries: list[ModelEntry] = []
        for raw_entry in raw.get("models", []):
            entry = _parse_entry(raw_entry, source=resolved)
            if entry is not None:
                entries.append(entry)
        return cls(entries)

    def get(self, model_id: str) -> ModelEntry | None:
        """Renvoie l'entrée pour `model_id`, ou `None` si inconnue du registre."""
        return self._entries.get(model_id)

    def list(self) -> list[ModelEntry]:
        """Renvoie toutes les entrées valides du registre."""
        return list(self._entries.values())


def append_or_update_entry(
    *,
    model_id: str,
    backend: str,
    task: str,
    quant_policy: str,
    endpoint: dict[str, Any],
    registry_path: Path = DEFAULT_REGISTRY_PATH,
) -> None:
    """Ajoute ou met à jour une entrée dans le TOML du registre (écriture atomique).

    Vocabulaire fermé : `backend` et `task` sont validés. Toute valeur hors table
    → WARN + `ValueError` (l'appelant doit gérer l'erreur en 400/422, jamais un
    500 nu). L'écriture se fait via un fichier temporaire voisin + rename (atomique
    sur le même FS — aucune corruption partielle du TOML si le process est tué).

    Si `model_id` existe déjà dans le fichier, l'entrée est remplacée ; sinon,
    elle est appendée à la liste `[[models]]`.
    """
    if backend not in VALID_BACKENDS:
        logger.warning(
            "registry/append: backend %r hors vocab fermé %s — écriture refusée (model_id=%r)",
            backend,
            sorted(VALID_BACKENDS),
            model_id,
        )
        raise ValueError(
            f"backend {backend!r} hors vocab fermé {sorted(VALID_BACKENDS)} — entrée non écrite."
        )
    if task not in VALID_TASKS:
        logger.warning(
            "registry/append: task %r hors vocab fermé %s — écriture refusée (model_id=%r)",
            task,
            sorted(VALID_TASKS),
            model_id,
        )
        raise ValueError(
            f"task {task!r} hors vocab fermé {sorted(VALID_TASKS)} — entrée non écrite."
        )

    # Lecture du TOML courant (peut ne pas exister encore).
    if registry_path.exists():
        with registry_path.open("rb") as fh:
            raw = tomllib.load(fh)
    else:
        raw = {}

    models: list[dict[str, Any]] = raw.get("models", [])

    # Construit le bloc de la nouvelle entrée.
    new_block: dict[str, Any] = {
        "model_id": model_id,
        "backend": backend,
        "task": task,
        "quant_policy": quant_policy,
        "endpoint": endpoint,
    }

    # Cherche si model_id existe déjà ; remplace ou ajoute.
    replaced = False
    for i, entry in enumerate(models):
        if entry.get("model_id") == model_id:
            models[i] = new_block
            replaced = True
            break
    if not replaced:
        models.append(new_block)

    # Sérialise en TOML manuellement (tomllib est read-only ; on ne veut pas
    # dépendre de tomli-w — on sérialise à la main le sous-ensemble utilisé ici).
    toml_lines = _serialize_registry_toml(raw, models)

    # Écriture atomique : fichier temporaire dans le même répertoire + rename.
    dir_ = registry_path.parent
    dir_.mkdir(parents=True, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(dir=dir_, prefix=".registry.toml.tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(toml_lines)
        Path(tmp_path).rename(registry_path)
    except Exception:
        try:
            Path(tmp_path).unlink(missing_ok=True)
        except Exception:
            pass
        raise

    action = "mise à jour" if replaced else "ajoutée"
    logger.info(
        "registry/append: entrée %s (model_id=%r, backend=%r, task=%r)",
        action,
        model_id,
        backend,
        task,
    )


def _serialize_registry_toml(raw: dict[str, Any], models: list[dict[str, Any]]) -> str:
    """Sérialise le registre en TOML (sous-ensemble strict du format registry.toml).

    Ne gère que les entrées `[[models]]` passées en argument — les clés top-level
    non-`models` éventuellement présentes dans `raw` (ex. section `[meta]`) ne sont
    PAS ré-émises dans la sortie. Les commentaires du fichier d'origine sont également
    perdus (tomllib est read-only et on ne dépend pas de tomli-w).

    Limitation documentée : si le registre contient des sections top-level autres que
    `[[models]]`, elles seront silencieusement absentes du fichier réécrit. En pratique
    le fichier `jbr_inference/models/registry.toml` livré n'a que des `[[models]]`, donc pas de
    perte
    en V-actuelle. Correctif futur : migrer vers `tomli-w` (V-next).

    Pas de dépendance externe : on n'utilise pas `tomli-w` pour garder le venv de
    base minimal (dep déjà déclarée : httpx, fastapi, uvicorn, pydantic).
    """
    lines: list[str] = []

    for model in models:
        lines.append("[[models]]")
        model_id = model.get("model_id", "")
        backend = model.get("backend", "")
        task = model.get("task", "")
        quant_policy = model.get("quant_policy", "")
        endpoint: dict[str, Any] = model.get("endpoint", {})

        lines.append(f"model_id = {_toml_str(model_id)}")
        lines.append(f"backend = {_toml_str(backend)}")
        lines.append(f"task = {_toml_str(task)}")
        lines.append(f"quant_policy = {_toml_str(quant_policy)}")

        if endpoint:
            lines.append("")
            lines.append("[models.endpoint]")
            for k, v in endpoint.items():
                lines.append(f"{k} = {_toml_value(v)}")

        lines.append("")

    return "\n".join(lines)


def _toml_str(s: str) -> str:
    """Sérialise une chaîne TOML (guillemets doubles, échappement minimal)."""
    escaped = s.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n")
    return f'"{escaped}"'


def _toml_value(v: Any) -> str:
    """Sérialise une valeur TOML scalaire (str, int, float, bool)."""
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, int):
        return str(v)
    if isinstance(v, float):
        return str(v)
    if isinstance(v, str):
        return _toml_str(v)
    # Fallback : chaîne
    return _toml_str(str(v))


def _parse_entry(raw: dict[str, Any], *, source: Path) -> ModelEntry | None:
    model_id = raw.get("model_id")
    backend = raw.get("backend")
    task = raw.get("task")

    if not model_id or not isinstance(model_id, str):
        logger.warning(
            "jbr_inference.models.registry: entrée écartée"
            " (model_id manquant ou invalide) : raw=%r (source=%s)",
            raw,
            source,
        )
        return None
    if backend not in VALID_BACKENDS:
        logger.warning(
            "jbr_inference.models.registry: entrée écartée (backend %r hors vocab fermé %s) : "
            "model_id=%r (source=%s)",
            backend,
            sorted(VALID_BACKENDS),
            model_id,
            source,
        )
        return None
    if task not in VALID_TASKS:
        logger.warning(
            "jbr_inference.models.registry: entrée écartée (task %r hors vocab fermé %s) : "
            "model_id=%r (source=%s)",
            task,
            sorted(VALID_TASKS),
            model_id,
            source,
        )
        return None

    return ModelEntry(
        model_id=model_id,
        backend=backend,
        task=task,
        quant_policy=raw.get("quant_policy", ""),
        endpoint=raw.get("endpoint", {}),
    )
