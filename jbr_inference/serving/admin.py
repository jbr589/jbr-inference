"""Router admin — surface de management opt-in.

Monté dans `jbr_inference/serving/app.py` UNIQUEMENT si `JBR_INFERENCE_ENABLE_ADMIN=1`
(vocabulaire fermé — seule la valeur exacte `"1"` active le router ; toute
autre valeur ⇒ router non monté, 404 sur /admin/*).

Routes disponibles :
  POST /admin/models/activate    {model_id: str}     → active un modèle GPU (stop→start).
  POST /admin/models/deactivate  {model_id: str}     → décharge le modèle GPU actif, libère la VRAM.
  POST /admin/models/download    {repo_id, filename} → lance un job de téléchargement HF.
  GET  /admin/models/download/{job_id}               → polling de l'état du job.

Toutes les routes /admin/* sont protégées par la garde Origin fail-closed
(`jbr_inference/serving/origin_guard.py`) — montée comme middleware dans
`jbr_inference/serving/app.py`, AVANT toute I/O sur ces routes.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from fastapi import APIRouter, BackgroundTasks
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from jbr_inference.backends.gpu.lifecycle import GpuLifecycleManager
from jbr_inference.serving.download import DownloadJob, DownloadRegistry, build_hf_url, run_download
from jbr_inference.serving.errors import ServingError

logger = logging.getLogger(__name__)

# Répertoire de destination des poids (relatif à la racine du repo).
# Correspond à la règle .gitignore `models/weights/` — jamais committés.
_WEIGHTS_SUBDIR = "models/weights"


def _validate_filename(filename: str) -> None:
    """Valide `filename` fail-closed : rejette tout ce qui peut s'échapper de weights_dir.

    Règle : `Path(filename).name == filename` attrape :
    - les séparateurs `/` et `\\` (ex. `foo/bar.gguf`, `foo\\bar.gguf`),
    - les segments `..` (ex. `../registry.toml`),
    - les chemins absolus (ex. `/etc/passwd`),
    - les valeurs vides, `.` et `..`.

    Lève `ServingError` 400 avec code `"invalid_filename"` si la validation échoue.
    """
    if not filename or filename in (".", ".."):
        raise ServingError(
            400,
            f"filename invalide {filename!r} : valeur vide, '.' ou '..' refusée.",
            error_type="invalid_request_error",
            code="invalid_filename",
        )
    p = Path(filename)
    if p.name != filename:
        raise ServingError(
            400,
            (
                f"filename invalide {filename!r} : doit être un nom de fichier simple "
                "(sans séparateur de chemin, segments '..', ni chemin absolu)."
            ),
            error_type="invalid_request_error",
            code="invalid_filename",
        )


class ActivateRequest(BaseModel):
    model_id: str


class DownloadRequest(BaseModel):
    repo_id: str
    filename: str


def build_admin_router(
    manager: GpuLifecycleManager,
    *,
    download_registry: DownloadRegistry | None = None,
    weights_dir: Path | None = None,
    repo_root: Path | None = None,
) -> APIRouter:
    """Construit le router admin FastAPI câblé sur `manager`.

    Retourne un `APIRouter` à monter avec `app.include_router(router, prefix="/admin")`.

    `download_registry` : registre des jobs en mémoire. Si None, un registre partagé
    est créé pour cette instance de router.
    `weights_dir` : répertoire de destination des poids. Si None, résolu depuis la
    racine du repo (`<cwd>/models/weights`).
    `repo_root` : racine du repo (pour le champ `endpoint.model_path` relatif). Si
    None, utilise `Path.cwd()`.
    """
    from jbr_inference.backends.gpu.lifecycle import ActivateError

    _registry = download_registry if download_registry is not None else DownloadRegistry()
    _repo_root = repo_root if repo_root is not None else Path.cwd()
    _weights_dir = weights_dir if weights_dir is not None else _repo_root / _WEIGHTS_SUBDIR

    router = APIRouter(tags=["admin"])

    @router.post("/models/activate")
    def activate_model(req: ActivateRequest) -> Any:
        """Active (stop→start) le modèle GPU `model_id`.

        - 200 : switch réussi.
        - 404 : model_id inconnu du registre, backend≠gpu, ou model_path manquant.
        - 500 nu jamais : toute erreur est enveloppée dans `{"error": {...}}`.
        """
        try:
            manager.activate(req.model_id)
        except ActivateError as exc:
            return JSONResponse(
                status_code=404,
                content=_error_body(
                    message=str(exc),
                    error_type="invalid_request_error",
                    code=exc.code,
                ),
            )
        except Exception as exc:
            logger.exception("admin/activate: erreur inattendue pour model_id=%r", req.model_id)
            return JSONResponse(
                status_code=500,
                content=_error_body(
                    message=f"Unexpected error during activate: {exc}",
                    error_type="internal_error",
                    code="internal_error",
                ),
            )
        return {"status": "ok", "model_id": req.model_id}

    @router.post("/models/deactivate")
    def deactivate_model(req: ActivateRequest) -> Any:
        """Décharge le modèle GPU `model_id`, libère la VRAM sans en charger un autre.

        - 200 : déchargement réussi (ou modèle déjà déchargé — idempotent).
        - 404 : model_id inconnu du registre (code `model_not_found`) ou backend≠gpu
                (code `not_gpu_backend`).
        - 500 nu jamais : toute erreur est enveloppée dans `{"error": {...}}`.

        Idempotence : si aucun modèle n'est chargé quand la route est appelée,
        la réponse est toujours 200 `{"status":"unloaded","model_id":<id>}`.
        """
        try:
            manager.deactivate(req.model_id)
        except ActivateError as exc:
            return JSONResponse(
                status_code=404,
                content=_error_body(
                    message=str(exc),
                    error_type="invalid_request_error",
                    code=exc.code,
                ),
            )
        except Exception as exc:
            logger.exception("admin/deactivate: erreur inattendue pour model_id=%r", req.model_id)
            return JSONResponse(
                status_code=500,
                content=_error_body(
                    message=f"Unexpected error during deactivate: {exc}",
                    error_type="internal_error",
                    code="internal_error",
                ),
            )
        return {"status": "unloaded", "model_id": req.model_id}

    # --- Point d'entrée download ---

    @router.post("/models/download")
    async def start_download(req: DownloadRequest, background_tasks: BackgroundTasks) -> Any:
        """Lance un job de téléchargement HF en arrière-plan.

        Body : `{repo_id: str, filename: str}` — jamais une URL brute.
        Le serveur construit l'URL `https://huggingface.co/<repo_id>/resolve/main/<filename>`.

        - 202 : job créé, renvoie `{job_id, status, message}`.
        - 400 : repo_id/filename invalide ou host hors allowlist.
        - 409 : un download pour ce filename est déjà en cours.
        - 503 : erreur interne inattendue au lancement.
        """
        # Validation du filename (fail-closed, anti path-traversal).
        try:
            _validate_filename(req.filename)
        except ServingError as exc:
            return JSONResponse(
                status_code=exc.status_code,
                content=exc.to_body(),
            )

        # Validation allowlist (fail-closed).
        try:
            build_hf_url(req.repo_id, req.filename)
        except ValueError as exc:
            return JSONResponse(
                status_code=400,
                content=_error_body(
                    message=str(exc),
                    error_type="invalid_request_error",
                    code="download_host_not_allowed",
                ),
            )

        # Vérification de conflit : un job en cours pour le même filename.
        for existing in _registry.all():
            if existing.filename == req.filename and existing.status in (
                "pending",
                "downloading",
                "verifying",
            ):
                return JSONResponse(
                    status_code=409,
                    content=_error_body(
                        message=(
                            f"Un download est déjà en cours pour le fichier "
                            f"{req.filename!r} (job_id={existing.job_id!r}, "
                            f"status={existing.status!r})."
                        ),
                        error_type="conflict_error",
                        code="download_already_in_progress",
                    ),
                )

        dest_path = str(_weights_dir / req.filename)
        job = await _registry.create(
            repo_id=req.repo_id,
            filename=req.filename,
            dest_path=dest_path,
        )

        # Calcul du chemin relatif pour l'entrée de registre (model_path relatif à repo_root).
        try:
            model_path_rel = str((_weights_dir / req.filename).relative_to(_repo_root))
        except ValueError:
            # Si weights_dir est hors de repo_root (cas de test), on utilise le chemin absolu.
            model_path_rel = dest_path

        # Lance le download en arrière-plan.
        background_tasks.add_task(
            _download_and_register,
            job=job,
            weights_dir=_weights_dir,
            model_path_rel=model_path_rel,
            registry=manager._registry,
        )

        logger.info(
            "admin/download: job lancé (job_id=%s, repo_id=%r, filename=%r)",
            job.job_id,
            req.repo_id,
            req.filename,
        )
        return JSONResponse(
            status_code=202,
            content={
                "job_id": job.job_id,
                "status": job.status,
                "message": f"Download démarré pour {req.repo_id}/{req.filename}.",
            },
        )

    @router.get("/models/download/{job_id}")
    def get_download_status(job_id: str) -> Any:
        """Polling de l'état d'un job de téléchargement.

        - 200 : état courant `{job_id, status, total_bytes, received_bytes, pct, sha256?, error?}`.
        - 404 : job_id inconnu.
        """
        job = _registry.get(job_id)
        if job is None:
            return JSONResponse(
                status_code=404,
                content=_error_body(
                    message=f"Job {job_id!r} inconnu du registre de download.",
                    error_type="invalid_request_error",
                    code="download_job_not_found",
                ),
            )
        return _job_to_dict(job)

    return router


# ---------------------------------------------------------------------------
# Helpers privés
# ---------------------------------------------------------------------------


async def _download_and_register(
    job: DownloadJob,
    *,
    weights_dir: Path,
    model_path_rel: str,
    # ModelRegistry (évite l'import circulaire au niveau des types)
    registry: Any,
) -> None:
    """Wrapper de tâche de fond : download + création de l'entrée de registre.

    Appelé par `BackgroundTasks.add_task()`.
    """
    import httpx as _httpx

    async with _httpx.AsyncClient(follow_redirects=True, timeout=600.0) as client:
        await run_download(job, weights_dir=weights_dir, client=client)

    if job.status == "done":
        _register_downloaded_model(job, model_path_rel=model_path_rel, registry=registry)


def _register_downloaded_model(
    job: DownloadJob,
    *,
    model_path_rel: str,
    registry: Any,
) -> None:
    """Crée/met à jour l'entrée registre après un download réussi.

    `backend` et `task` sont déduits du contexte par défaut (gpu/chat) car le
    download cible des GGUF pour llama.cpp. Le champ `endpoint.model_path`
    porte le chemin local (relatif à la racine du repo).

    Vocab fermé : backend={gpu,npu,fake}, task={chat,anonymize}. Toute valeur
    hors table ⇒ WARN via `append_or_update_entry` (qui lève ValueError —
    logué, jamais propagé en 500 nu depuis une tâche de fond).
    """
    from jbr_inference.models.registry import DEFAULT_REGISTRY_PATH, append_or_update_entry

    # Dérive model_id depuis le filename (sans extension .gguf, en minuscules).
    filename_stem = job.filename
    if filename_stem.lower().endswith(".gguf"):
        filename_stem = filename_stem[:-5]
    model_id = filename_stem.lower()

    try:
        append_or_update_entry(
            model_id=model_id,
            backend="gpu",
            task="chat",
            quant_policy=f"GGUF (téléchargé depuis {job.repo_id}/{job.filename})",
            endpoint={
                "model_path": model_path_rel,
                "base_url": "http://127.0.0.1:8081",
                "note": (
                    f"Téléchargé automatiquement depuis "
                    f"https://huggingface.co/{job.repo_id}/resolve/main/{job.filename}. "
                    f"sha256={job.sha256}"
                ),
            },
            registry_path=DEFAULT_REGISTRY_PATH,
        )
        logger.info(
            "admin/download: entrée registre créée/mise à jour (model_id=%r, model_path=%r)",
            model_id,
            model_path_rel,
        )
    except Exception as exc:
        logger.error(
            "admin/download: échec de la création d'entrée registre (job_id=%s, model_id=%r): %s",
            job.job_id,
            model_id,
            exc,
            exc_info=True,
        )


def _job_to_dict(job: DownloadJob) -> dict[str, Any]:
    """Sérialise un DownloadJob en dict JSON."""
    d: dict[str, Any] = {
        "job_id": job.job_id,
        "repo_id": job.repo_id,
        "filename": job.filename,
        "status": job.status,
        "total_bytes": job.total_bytes,
        "received_bytes": job.received_bytes,
        "pct": job.pct,
    }
    if job.sha256 is not None:
        d["sha256"] = job.sha256
    if job.error is not None:
        d["error"] = job.error
    return d


def _error_body(*, message: str, error_type: str, code: str) -> dict[str, Any]:
    """Enveloppe JSON d'erreur homogène avec le contrat jbr_inference/serving/errors.py."""
    return {"error": {"message": message, "type": error_type, "code": code}}
