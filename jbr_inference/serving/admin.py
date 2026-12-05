"""Admin router — opt-in management surface.

Mounted in `jbr_inference/serving/app.py` ONLY if `JBR_INFERENCE_ENABLE_ADMIN=1`
(closed vocabulary — only the exact value `"1"` enables the router; any
other value ⇒ router not mounted, 404 on /admin/*).

Available routes:
  POST /admin/models/activate    {model_id: str}     → activates a GPU model (stop→start).
  POST /admin/models/deactivate  {model_id: str}     → unloads the active GPU model, frees the VRAM.
  POST /admin/models/download    {repo_id, filename} → starts an HF download job.
  GET  /admin/models/download/{job_id}               → polls the job state.

All /admin/* routes are protected by the fail-closed Origin guard
(`jbr_inference/serving/origin_guard.py`) — mounted as middleware in
`jbr_inference/serving/app.py`, BEFORE any I/O on these routes.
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

# Destination directory of the weights (relative to the repo root).
# Matches the .gitignore rule `models/weights/` — never committed.
_WEIGHTS_SUBDIR = "models/weights"


def _validate_filename(filename: str) -> None:
    """Validate `filename` fail-closed: reject anything that could escape weights_dir.

    Rule: `Path(filename).name == filename` catches:
    - the `/` and `\\` separators (e.g. `foo/bar.gguf`, `foo\\bar.gguf`),
    - `..` segments (e.g. `../registry.toml`),
    - absolute paths (e.g. `/etc/passwd`),
    - empty values, `.` and `..`.

    Raises `ServingError` 400 with code `"invalid_filename"` if validation fails.
    """
    if not filename or filename in (".", ".."):
        raise ServingError(
            400,
            f"invalid filename {filename!r}: empty value, '.' or '..' refused.",
            error_type="invalid_request_error",
            code="invalid_filename",
        )
    p = Path(filename)
    if p.name != filename:
        raise ServingError(
            400,
            (
                f"invalid filename {filename!r}: must be a simple file name "
                "(no path separator, no '..' segments, no absolute path)."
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
    """Build the FastAPI admin router wired to `manager`.

    Returns an `APIRouter` to mount with `app.include_router(router, prefix="/admin")`.

    `download_registry`: in-memory job registry. If None, a shared registry
    is created for this router instance.
    `weights_dir`: destination directory of the weights. If None, resolved from the
    repo root (`<cwd>/models/weights`).
    `repo_root`: repo root (for the relative `endpoint.model_path` field). If
    None, uses `Path.cwd()`.
    """
    from jbr_inference.backends.gpu.lifecycle import ActivateError

    _registry = download_registry if download_registry is not None else DownloadRegistry()
    _repo_root = repo_root if repo_root is not None else Path.cwd()
    _weights_dir = weights_dir if weights_dir is not None else _repo_root / _WEIGHTS_SUBDIR

    router = APIRouter(tags=["admin"])

    @router.post("/models/activate")
    def activate_model(req: ActivateRequest) -> Any:
        """Activate (stop→start) the GPU model `model_id`.

        - 200: switch succeeded.
        - 404: model_id unknown to the registry, backend≠gpu, or model_path missing.
        - Never a bare 500: every error is wrapped in `{"error": {...}}`.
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
            logger.exception("admin/activate: unexpected error for model_id=%r", req.model_id)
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
        """Unload the GPU model `model_id`, freeing the VRAM without loading another.

        - 200: unload succeeded (or model already unloaded — idempotent).
        - 404: model_id unknown to the registry (code `model_not_found`) or backend≠gpu
                (code `not_gpu_backend`).
        - Never a bare 500: every error is wrapped in `{"error": {...}}`.

        Idempotence: if no model is loaded when the route is called,
        the response is still 200 `{"status":"unloaded","model_id":<id>}`.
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
            logger.exception("admin/deactivate: unexpected error for model_id=%r", req.model_id)
            return JSONResponse(
                status_code=500,
                content=_error_body(
                    message=f"Unexpected error during deactivate: {exc}",
                    error_type="internal_error",
                    code="internal_error",
                ),
            )
        return {"status": "unloaded", "model_id": req.model_id}

    # --- Download entry point ---

    @router.post("/models/download")
    async def start_download(req: DownloadRequest, background_tasks: BackgroundTasks) -> Any:
        """Start an HF download job in the background.

        Body: `{repo_id: str, filename: str}` — never a raw URL.
        The server builds the URL `https://huggingface.co/<repo_id>/resolve/main/<filename>`.

        - 202: job created, returns `{job_id, status, message}`.
        - 400: invalid repo_id/filename or host outside the allowlist.
        - 409: a download for this filename is already in progress.
        - 503: unexpected internal error at start-up.
        """
        # Filename validation (fail-closed, anti path-traversal).
        try:
            _validate_filename(req.filename)
        except ServingError as exc:
            return JSONResponse(
                status_code=exc.status_code,
                content=exc.to_body(),
            )

        # Allowlist validation (fail-closed).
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

        # Conflict check: a job already in progress for the same filename.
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
                            f"A download is already in progress for the file "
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

        # Compute the relative path for the registry entry (model_path relative to repo_root).
        try:
            model_path_rel = str((_weights_dir / req.filename).relative_to(_repo_root))
        except ValueError:
            # If weights_dir is outside repo_root (test case), use the absolute path.
            model_path_rel = dest_path

        # Start the download in the background.
        background_tasks.add_task(
            _download_and_register,
            job=job,
            weights_dir=_weights_dir,
            model_path_rel=model_path_rel,
            registry=manager._registry,
        )

        logger.info(
            "admin/download: job started (job_id=%s, repo_id=%r, filename=%r)",
            job.job_id,
            req.repo_id,
            req.filename,
        )
        return JSONResponse(
            status_code=202,
            content={
                "job_id": job.job_id,
                "status": job.status,
                "message": f"Download started for {req.repo_id}/{req.filename}.",
            },
        )

    @router.get("/models/download/{job_id}")
    def get_download_status(job_id: str) -> Any:
        """Poll the state of a download job.

        - 200: current state `{job_id, status, total_bytes, received_bytes, pct, sha256?, error?}`.
        - 404: unknown job_id.
        """
        job = _registry.get(job_id)
        if job is None:
            return JSONResponse(
                status_code=404,
                content=_error_body(
                    message=f"Job {job_id!r} unknown to the download registry.",
                    error_type="invalid_request_error",
                    code="download_job_not_found",
                ),
            )
        return _job_to_dict(job)

    return router


# ---------------------------------------------------------------------------
# Private helpers
# ---------------------------------------------------------------------------


async def _download_and_register(
    job: DownloadJob,
    *,
    weights_dir: Path,
    model_path_rel: str,
    # ModelRegistry (avoids the circular import at type level)
    registry: Any,
) -> None:
    """Background task wrapper: download + creation of the registry entry.

    Called by `BackgroundTasks.add_task()`.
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
    """Create/update the registry entry after a successful download.

    `backend` and `task` are deduced from the default context (gpu/chat) because the
    download targets GGUF files for llama.cpp. The `endpoint.model_path` field
    carries the local path (relative to the repo root).

    Closed vocabulary: backend={gpu,npu,fake}, task={chat,anonymize}. Any value
    outside the table ⇒ WARN via `append_or_update_entry` (which raises ValueError —
    logged, never propagated as a bare 500 from a background task).
    """
    from jbr_inference.models.registry import DEFAULT_REGISTRY_PATH, append_or_update_entry

    # Derive model_id from the filename (without the .gguf extension, lower-cased).
    filename_stem = job.filename
    if filename_stem.lower().endswith(".gguf"):
        filename_stem = filename_stem[:-5]
    model_id = filename_stem.lower()

    try:
        append_or_update_entry(
            model_id=model_id,
            backend="gpu",
            task="chat",
            quant_policy=f"GGUF (downloaded from {job.repo_id}/{job.filename})",
            endpoint={
                "model_path": model_path_rel,
                "base_url": "http://127.0.0.1:8081",
                "note": (
                    f"Downloaded automatically from "
                    f"https://huggingface.co/{job.repo_id}/resolve/main/{job.filename}. "
                    f"sha256={job.sha256}"
                ),
            },
            registry_path=DEFAULT_REGISTRY_PATH,
        )
        logger.info(
            "admin/download: registry entry created/updated (model_id=%r, model_path=%r)",
            model_id,
            model_path_rel,
        )
    except Exception as exc:
        logger.error(
            "admin/download: registry entry creation failed (job_id=%s, model_id=%r): %s",
            job.job_id,
            model_id,
            exc,
            exc_info=True,
        )


def _job_to_dict(job: DownloadJob) -> dict[str, Any]:
    """Convert a DownloadJob to a JSON dict."""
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
    """JSON error envelope consistent with the jbr_inference/serving/errors.py contract."""
    return {"error": {"message": message, "type": error_type, "code": code}}
