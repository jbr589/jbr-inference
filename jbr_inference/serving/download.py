"""GGUF model download engine from Hugging Face.

Pure and testable — no FastAPI dependency; the httpx transport can be injected
through `httpx.MockTransport` for offline CI tests.

Contract:
- URL built here from (repo_id, filename), never accepted raw from the client.
- `huggingface.co` allowlist only, checked fail-closed on the resolved host.
- Progress by polling: in-memory job registry (`DownloadRegistry`).
- Atomic write (temporary file + rename).
- sha256 computed while streaming (never all in memory).

Closed state vocabulary: pending | downloading | verifying | done | error.
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
import os
import tempfile
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Literal
from urllib.parse import urlparse

import httpx

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Closed vocabulary of a job's state
# ---------------------------------------------------------------------------

JobStatus = Literal["pending", "downloading", "verifying", "done", "error"]

#: Allowed Hugging Face host (allowlist, fail-closed).
_ALLOWED_HF_HOST = "huggingface.co"

#: Hugging Face URL template for a public GGUF file (main branch).
_HF_URL_TEMPLATE = "https://huggingface.co/{repo_id}/resolve/main/{filename}"

#: Read chunk size (64 KB) — balance between RAM and system calls.
_CHUNK_SIZE = 65_536


# ---------------------------------------------------------------------------
# A job's state entry
# ---------------------------------------------------------------------------


@dataclass
class DownloadJob:
    """Current state of a download job.

    All fields are primitives to allow direct JSON serialisation.
    The `error` field is only set in the `error` state.
    The `sha256` field is only set in the `done` state.
    """

    job_id: str
    repo_id: str
    filename: str
    dest_path: str  # absolute final destination path (models/weights/<filename>)
    status: JobStatus = "pending"
    total_bytes: int | None = None  # None if the HEAD did not return Content-Length
    received_bytes: int = 0
    pct: float = 0.0
    sha256: str | None = None
    error: str | None = None


# ---------------------------------------------------------------------------
# In-memory job registry
# ---------------------------------------------------------------------------


class DownloadRegistry:
    """In-memory registry of active and finished download jobs.

    Lifecycle:
      create() → returns a new DownloadJob (pending state)
      get(job_id) → returns the current state or None
      all() → returns all jobs

    Safe through asyncio.Lock (the engine is asyncio, not threaded).
    """

    def __init__(self) -> None:
        self._jobs: dict[str, DownloadJob] = {}
        self._lock = asyncio.Lock()

    async def create(self, *, repo_id: str, filename: str, dest_path: str) -> DownloadJob:
        """Create a new job in the `pending` state and register it."""
        job = DownloadJob(
            job_id=str(uuid.uuid4()),
            repo_id=repo_id,
            filename=filename,
            dest_path=dest_path,
        )
        async with self._lock:
            self._jobs[job.job_id] = job
        return job

    def get(self, job_id: str) -> DownloadJob | None:
        """Return the job by its id, or None if it is unknown."""
        return self._jobs.get(job_id)

    def all(self) -> list[DownloadJob]:
        """Return all jobs (snapshot)."""
        return list(self._jobs.values())


# ---------------------------------------------------------------------------
# URL validator (huggingface.co allowlist, fail-closed)
# ---------------------------------------------------------------------------


def _assert_safe_filename(filename: str) -> None:
    """Fail-closed defensive guard on `filename` (callable independently of the HTTP handler).

    Same rule as `jbr_inference.serving.admin._validate_filename`: rejects any `filename`
    that is not a simple name (no separator, no `..`, not absolute).
    Raises `ValueError` (not `ServingError`) to stay free of any FastAPI dependency.
    """
    if not filename or filename in (".", ".."):
        raise ValueError(f"invalid filename {filename!r}: empty value, '.' or '..' refused.")
    p = Path(filename)
    if p.name != filename:
        raise ValueError(
            f"invalid filename {filename!r}: must be a simple file name "
            "(no path separator, no '..' segments, no absolute path)."
        )


def build_hf_url(repo_id: str, filename: str) -> str:
    """Build the HF resolve URL and validate the allowlist.

    Returns the URL if the host is `huggingface.co`.
    Raises `ValueError` (400) if the resolved host is outside the allowlist.

    The check is made on the host of the built URL — the client
    can never inject an arbitrary host through repo_id/filename
    (slashes in repo_id are legal on the HF side, e.g. `bartowski/Qwen2.5-0.5B-Instruct-GGUF`).
    """
    url = _HF_URL_TEMPLATE.format(repo_id=repo_id, filename=filename)
    parsed = urlparse(url)
    host = parsed.hostname or ""
    if host != _ALLOWED_HF_HOST:
        # Should not happen with the template, but defence in depth.
        raise ValueError(
            f"Host {host!r} outside the allowlist (only {_ALLOWED_HF_HOST!r} is allowed) — "
            "download refused (fail-closed)."
        )
    return url


# ---------------------------------------------------------------------------
# Asynchronous download engine
# ---------------------------------------------------------------------------


async def run_download(
    job: DownloadJob,
    *,
    weights_dir: Path,
    client: httpx.AsyncClient | None = None,
) -> None:
    """Download the HF file and update `job` as it goes.

    Must be started as a background task (BackgroundTask / asyncio.create_task).
    Writes to `weights_dir/<filename>` through a neighbouring temporary file + rename (atomic).

    `client`: if None, a default httpx client is built. Inject an
    `httpx.AsyncClient(transport=httpx.MockTransport(...))` for offline CI tests.

    Progress:
    - HEAD request → `total_bytes` via Content-Length.
    - Streaming GET → `received_bytes`, `pct` updated on each chunk.
    - sha256 computed while streaming.
    - At the end: `done` state, sha256 set.
    - On error: `error` state, `error` set.
    """
    # Defensive guard: validate the filename before building any path.
    _assert_safe_filename(job.filename)

    url = build_hf_url(job.repo_id, job.filename)
    own_client = client is None
    if own_client:
        client = httpx.AsyncClient(follow_redirects=True, timeout=600.0)

    try:
        # --- Step 1: HEAD for the total size ---
        try:
            head_resp = await client.head(url)
            head_resp.raise_for_status()
            content_length = head_resp.headers.get("content-length")
            if content_length is not None:
                job.total_bytes = int(content_length)
                logger.info(
                    "download: HEAD ok — total_bytes=%d (job_id=%s)",
                    job.total_bytes,
                    job.job_id,
                )
            else:
                logger.warning(
                    "download: Content-Length missing — byte-only progress (job_id=%s)",
                    job.job_id,
                )
        except Exception as exc:
            logger.warning(
                "download: HEAD failed (%s) — total_bytes unknown (job_id=%s)",
                exc,
                job.job_id,
            )
            job.total_bytes = None

        job.status = "downloading"

        # --- Step 2: streaming GET + sha256 ---
        weights_dir.mkdir(parents=True, exist_ok=True)
        dest = weights_dir / job.filename
        # Temporary file in the same directory (same filesystem) for the atomic rename.
        tmp_fd, tmp_path_str = tempfile.mkstemp(dir=weights_dir, prefix=f".{job.filename}.tmp")
        tmp_path = Path(tmp_path_str)
        sha = hashlib.sha256()

        try:
            with os.fdopen(tmp_fd, "wb") as tmp_file:
                async with client.stream("GET", url) as resp:
                    resp.raise_for_status()
                    async for chunk in resp.aiter_bytes(chunk_size=_CHUNK_SIZE):
                        tmp_file.write(chunk)
                        sha.update(chunk)
                        job.received_bytes += len(chunk)
                        if job.total_bytes:
                            job.pct = round(job.received_bytes / job.total_bytes * 100.0, 2)

            # --- Step 3: sha256 verification ---
            job.status = "verifying"
            digest = sha.hexdigest()
            logger.info(
                "download: sha256=%s (job_id=%s, filename=%r)",
                digest,
                job.job_id,
                job.filename,
            )

            # Atomic rename (same filesystem guaranteed by the tempfile in weights_dir).
            tmp_path.rename(dest)
            job.sha256 = digest
            job.pct = 100.0
            job.status = "done"
            logger.info(
                "download: finished (job_id=%s, dest=%s, sha256=%s)",
                job.job_id,
                dest,
                digest,
            )

        except Exception:
            # Clean up the temporary file on error.
            try:
                tmp_path.unlink(missing_ok=True)
            except Exception:
                pass
            raise

    except Exception as exc:
        job.status = "error"
        job.error = str(exc)
        logger.error(
            "download: error (job_id=%s, filename=%r): %s",
            job.job_id,
            job.filename,
            exc,
            exc_info=True,
        )
    finally:
        if own_client:
            await client.aclose()
