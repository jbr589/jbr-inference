"""Model->backend registry.

Single source of routing (`jbr_inference/serving/router.py`): mixed mode (several
active backends) emerges from here, never from a hard-coded coupling between
`jbr_inference/backends/gpu/` and `jbr_inference/backends/npu/`.

Closed vocabulary:
`backend` and `task` are validated at load time. A value outside the table is
**never** silently cast: the entry is **discarded** and a `WARNING` is
emitted on the module logger.

Download:
`append_or_update_entry()` adds or updates an entry in the TOML through an
atomic write (neighbouring temporary file + rename). It reuses the same
closed-vocabulary guards (WARN and discard) before any write.
"""

import logging
import os
import tempfile
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

#: Closed vocabulary of the `backend` field. Any value outside this set causes
#: the entry to be discarded (WARN) instead of being cast/propagated.
VALID_BACKENDS = frozenset({"gpu", "npu", "fake"})

#: Closed vocabulary of the `task` field. Likewise: outside the table => WARN + entry discarded.
VALID_TASKS = frozenset({"chat", "anonymize"})

#: Default registry, shipped with the package.
DEFAULT_REGISTRY_PATH = Path(__file__).parent / "registry.toml"


@dataclass(frozen=True)
class ModelEntry:
    """A validated entry of the model->backend registry."""

    model_id: str
    backend: str
    task: str
    quant_policy: str
    endpoint: dict[str, Any]


class ModelRegistry:
    """Loaded and validated model->backend registry — the only source of routing."""

    def __init__(self, entries: list[ModelEntry]) -> None:
        self._entries: dict[str, ModelEntry] = {entry.model_id: entry for entry in entries}

    @classmethod
    def load(cls, path: Path | str = DEFAULT_REGISTRY_PATH) -> "ModelRegistry":
        """Load and validate the TOML registry at `path` (default:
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
        """Return the entry for `model_id`, or `None` if the registry does not know it."""
        return self._entries.get(model_id)

    def list(self) -> list[ModelEntry]:
        """Return all valid entries of the registry."""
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
    """Add or update an entry in the registry TOML (atomic write).

    Closed vocabulary: `backend` and `task` are validated. Any value outside the table
    → WARN + `ValueError` (the caller must handle the error as 400/422, never a
    bare 500). The write goes through a neighbouring temporary file + rename (atomic
    on the same filesystem — no partial TOML corruption if the process is killed).

    If `model_id` already exists in the file, the entry is replaced; otherwise,
    it is appended to the `[[models]]` list.
    """
    if backend not in VALID_BACKENDS:
        logger.warning(
            "registry/append: backend %r outside the closed vocabulary %s"
            " — write refused (model_id=%r)",
            backend,
            sorted(VALID_BACKENDS),
            model_id,
        )
        raise ValueError(
            f"backend {backend!r} outside the closed vocabulary {sorted(VALID_BACKENDS)}"
            " — entry not written."
        )
    if task not in VALID_TASKS:
        logger.warning(
            "registry/append: task %r outside the closed vocabulary %s"
            " — write refused (model_id=%r)",
            task,
            sorted(VALID_TASKS),
            model_id,
        )
        raise ValueError(
            f"task {task!r} outside the closed vocabulary {sorted(VALID_TASKS)}"
            " — entry not written."
        )

    # Read the current TOML (it may not exist yet).
    if registry_path.exists():
        with registry_path.open("rb") as fh:
            raw = tomllib.load(fh)
    else:
        raw = {}

    models: list[dict[str, Any]] = raw.get("models", [])

    # Build the block of the new entry.
    new_block: dict[str, Any] = {
        "model_id": model_id,
        "backend": backend,
        "task": task,
        "quant_policy": quant_policy,
        "endpoint": endpoint,
    }

    # Look for an existing model_id; replace or add.
    replaced = False
    for i, entry in enumerate(models):
        if entry.get("model_id") == model_id:
            models[i] = new_block
            replaced = True
            break
    if not replaced:
        models.append(new_block)

    # Render the TOML by hand (tomllib is read-only; we do not want to
    # depend on tomli-w — we hand-write the subset used here).
    toml_lines = _serialize_registry_toml(raw, models)

    # Atomic write: temporary file in the same directory + rename.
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

    action = "updated" if replaced else "added"
    logger.info(
        "registry/append: entry %s (model_id=%r, backend=%r, task=%r)",
        action,
        model_id,
        backend,
        task,
    )


def _serialize_registry_toml(raw: dict[str, Any], models: list[dict[str, Any]]) -> str:
    """Render the registry as TOML (strict subset of the registry.toml format).

    Only handles the `[[models]]` entries passed as argument — top-level keys
    other than `models` that may be present in `raw` (e.g. a `[meta]` section) are
    NOT re-emitted in the output. The comments of the original file are also
    lost (tomllib is read-only and we do not depend on tomli-w).

    Documented limitation: if the registry contains top-level sections other than
    `[[models]]`, they will be silently absent from the rewritten file. In practice
    the shipped `jbr_inference/models/registry.toml` only has `[[models]]`, so there is no
    loss
    today. Future fix: migrate to `tomli-w`.

    No external dependency: we do not use `tomli-w`, to keep the base venv
    minimal (dependencies already declared: httpx, fastapi, uvicorn, pydantic).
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
    """Render a TOML string (double quotes, minimal escaping)."""
    escaped = s.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n")
    return f'"{escaped}"'


def _toml_value(v: Any) -> str:
    """Render a scalar TOML value (str, int, float, bool)."""
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, int):
        return str(v)
    if isinstance(v, float):
        return str(v)
    if isinstance(v, str):
        return _toml_str(v)
    # Fallback: string
    return _toml_str(str(v))


def _parse_entry(raw: dict[str, Any], *, source: Path) -> ModelEntry | None:
    model_id = raw.get("model_id")
    backend = raw.get("backend")
    task = raw.get("task")

    if not model_id or not isinstance(model_id, str):
        logger.warning(
            "jbr_inference.models.registry: entry discarded"
            " (model_id missing or invalid): raw=%r (source=%s)",
            raw,
            source,
        )
        return None
    if backend not in VALID_BACKENDS:
        logger.warning(
            "jbr_inference.models.registry: entry discarded"
            " (backend %r outside the closed vocabulary %s): "
            "model_id=%r (source=%s)",
            backend,
            sorted(VALID_BACKENDS),
            model_id,
            source,
        )
        return None
    if task not in VALID_TASKS:
        logger.warning(
            "jbr_inference.models.registry: entry discarded"
            " (task %r outside the closed vocabulary %s): "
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
