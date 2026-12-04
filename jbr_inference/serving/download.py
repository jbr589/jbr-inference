"""Moteur de téléchargement de modèle GGUF depuis Hugging Face.

Pur et testable — aucune dépendance FastAPI ; le transport httpx est injectable
via `httpx.MockTransport` pour les tests CI offline.

Contrat :
- URL construite ici depuis (repo_id, filename), jamais acceptée brute du client.
- Allowlist `huggingface.co` seule, vérifiée fail-closed sur le host résolu.
- Progression par polling : registre de jobs en mémoire (`DownloadRegistry`).
- Écriture atomique (fichier temporaire + rename).
- Calcul sha256 en streaming (jamais tout en mémoire).

Vocabulaire d'état fermé : pending | downloading | verifying | done | error.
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
# Vocabulaire fermé de l'état d'un job
# ---------------------------------------------------------------------------

JobStatus = Literal["pending", "downloading", "verifying", "done", "error"]

#: Host Hugging Face autorisé (allowlist, fail-closed).
_ALLOWED_HF_HOST = "huggingface.co"

#: Gabarit d'URL Hugging Face pour un fichier GGUF public (branche main).
_HF_URL_TEMPLATE = "https://huggingface.co/{repo_id}/resolve/main/{filename}"

#: Taille du chunk de lecture (64 Ko) — équilibre entre RAM et appels système.
_CHUNK_SIZE = 65_536


# ---------------------------------------------------------------------------
# Entrée d'état d'un job
# ---------------------------------------------------------------------------


@dataclass
class DownloadJob:
    """État courant d'un job de téléchargement.

    Tous les champs sont primitifs pour permettre la sérialisation JSON directe.
    Le champ `error` n'est renseigné qu'à l'état `error`.
    Le champ `sha256` n'est renseigné qu'à l'état `done`.
    """

    job_id: str
    repo_id: str
    filename: str
    dest_path: str  # chemin absolu de destination final (models/weights/<filename>)
    status: JobStatus = "pending"
    total_bytes: int | None = None  # None si le HEAD n'a pas renvoyé Content-Length
    received_bytes: int = 0
    pct: float = 0.0
    sha256: str | None = None
    error: str | None = None


# ---------------------------------------------------------------------------
# Registre de jobs en mémoire
# ---------------------------------------------------------------------------


class DownloadRegistry:
    """Registre en mémoire des jobs de téléchargement actifs et terminés.

    Cycle de vie :
      create() → renvoie un nouveau DownloadJob (état pending)
      get(job_id) → renvoie l'état courant ou None
      all() → renvoie tous les jobs

    Thread-safe par asyncio.Lock (le moteur est asyncio, pas threadé).
    """

    def __init__(self) -> None:
        self._jobs: dict[str, DownloadJob] = {}
        self._lock = asyncio.Lock()

    async def create(self, *, repo_id: str, filename: str, dest_path: str) -> DownloadJob:
        """Crée un nouveau job en état `pending` et l'enregistre."""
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
        """Renvoie le job par son id, ou None s'il est inconnu."""
        return self._jobs.get(job_id)

    def all(self) -> list[DownloadJob]:
        """Renvoie tous les jobs (snapshot)."""
        return list(self._jobs.values())


# ---------------------------------------------------------------------------
# Validateur d'URL (allowlist huggingface.co, fail-closed)
# ---------------------------------------------------------------------------


def _assert_safe_filename(filename: str) -> None:
    """Garde défensive fail-closed sur `filename` (appelable indépendamment du handler HTTP).

    Même règle que `jbr_inference.serving.admin._validate_filename` : rejette tout `filename`
    qui ne serait pas un nom simple (sans séparateur, sans `..`, non absolu).
    Lève `ValueError` (pas `ServingError`) pour rester sans dépendance FastAPI.
    """
    if not filename or filename in (".", ".."):
        raise ValueError(f"filename invalide {filename!r} : valeur vide, '.' ou '..' refusée.")
    p = Path(filename)
    if p.name != filename:
        raise ValueError(
            f"filename invalide {filename!r} : doit être un nom de fichier simple "
            "(sans séparateur de chemin, segments '..', ni chemin absolu)."
        )


def build_hf_url(repo_id: str, filename: str) -> str:
    """Construit l'URL HF de résolution et valide l'allowlist.

    Renvoie l'URL si le host est `huggingface.co`.
    Lève `ValueError` (400) si le host résolu est hors allowlist.

    La vérification se fait sur le host de l'URL construite — le client
    ne peut jamais injecter un host arbitraire via repo_id/filename
    (les slashes dans repo_id sont légaux côté HF, ex. `bartowski/Qwen2.5-0.5B-Instruct-GGUF`).
    """
    url = _HF_URL_TEMPLATE.format(repo_id=repo_id, filename=filename)
    parsed = urlparse(url)
    host = parsed.hostname or ""
    if host != _ALLOWED_HF_HOST:
        # Ne devrait pas arriver avec le template, mais défense en profondeur.
        raise ValueError(
            f"Host {host!r} hors allowlist (seul {_ALLOWED_HF_HOST!r} est autorisé) — "
            "download refusé (fail-closed)."
        )
    return url


# ---------------------------------------------------------------------------
# Moteur de téléchargement asynchrone
# ---------------------------------------------------------------------------


async def run_download(
    job: DownloadJob,
    *,
    weights_dir: Path,
    client: httpx.AsyncClient | None = None,
) -> None:
    """Télécharge le fichier HF et met à jour `job` au fil de l'eau.

    Doit être lancé en tâche de fond (BackgroundTask / asyncio.create_task).
    Écrit dans `weights_dir/<filename>` via un fichier temporaire voisin + rename (atomique).

    `client` : si None, un client httpx par défaut est construit. Injectez un
    `httpx.AsyncClient(transport=httpx.MockTransport(...))` pour les tests CI offline.

    Progression :
    - Requête HEAD → `total_bytes` via Content-Length.
    - Streaming GET → `received_bytes`, `pct` mis à jour à chaque chunk.
    - Sha256 calculé en streaming.
    - À la fin : état `done`, sha256 renseigné.
    - En cas d'erreur : état `error`, `error` renseigné.
    """
    # Garde défensive : valide le filename avant toute construction de chemin.
    _assert_safe_filename(job.filename)

    url = build_hf_url(job.repo_id, job.filename)
    own_client = client is None
    if own_client:
        client = httpx.AsyncClient(follow_redirects=True, timeout=600.0)

    try:
        # --- Étape 1 : HEAD pour la taille totale ---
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
                    "download: Content-Length absent — progression en octets seulement (job_id=%s)",
                    job.job_id,
                )
        except Exception as exc:
            logger.warning(
                "download: HEAD échoué (%s) — total_bytes inconnu (job_id=%s)",
                exc,
                job.job_id,
            )
            job.total_bytes = None

        job.status = "downloading"

        # --- Étape 2 : GET en streaming + sha256 ---
        weights_dir.mkdir(parents=True, exist_ok=True)
        dest = weights_dir / job.filename
        # Fichier temporaire dans le même répertoire (même FS) pour le rename atomique.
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

            # --- Étape 3 : vérification sha256 ---
            job.status = "verifying"
            digest = sha.hexdigest()
            logger.info(
                "download: sha256=%s (job_id=%s, filename=%r)",
                digest,
                job.job_id,
                job.filename,
            )

            # Rename atomique (même FS garanti par tempfile dans weights_dir).
            tmp_path.rename(dest)
            job.sha256 = digest
            job.pct = 100.0
            job.status = "done"
            logger.info(
                "download: terminé (job_id=%s, dest=%s, sha256=%s)",
                job.job_id,
                dest,
                digest,
            )

        except Exception:
            # Nettoyage du fichier temporaire en cas d'erreur.
            try:
                tmp_path.unlink(missing_ok=True)
            except Exception:
                pass
            raise

    except Exception as exc:
        job.status = "error"
        job.error = str(exc)
        logger.error(
            "download: erreur (job_id=%s, filename=%r): %s",
            job.job_id,
            job.filename,
            exc,
            exc_info=True,
        )
    finally:
        if own_client:
            await client.aclose()
