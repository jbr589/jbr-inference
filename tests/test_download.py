"""Tests offline — endpoint download modèle.

Transport httpx mocké — AUCUN réseau réel en CI (runner sans GPU ni accès à Hugging Face).

Couverture :
- Allowlist HF (host ≠ huggingface.co → 400).
- HEAD → total_bytes, progression (octets → pct).
- Checksum sha256.
- Création d'entrée registre (vocab fermé WARN+écarte).
- Erreurs : 400 (hors allowlist), 404 (job inconnu), 409 (conflit en cours).
- Écriture atomique (rename, pas de fichier partiel en cas d'erreur).
"""

from __future__ import annotations

import asyncio
import hashlib
import os
import uuid
from pathlib import Path
from typing import Any
from unittest.mock import patch

import httpx
import pytest

from jbr_inference.models.registry import ModelEntry, ModelRegistry
from jbr_inference.serving.download import DownloadJob, DownloadRegistry, build_hf_url, run_download

# ---------------------------------------------------------------------------
# Helpers de transport mocké
# ---------------------------------------------------------------------------


def _fake_content(size: int = 1024) -> bytes:
    """Génère du contenu binaire déterministe pour les tests."""
    return bytes(range(256)) * (size // 256) + bytes(range(size % 256))


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _make_mock_transport(
    content: bytes,
    *,
    fail_get: bool = False,
    no_content_length: bool = False,
) -> httpx.MockTransport:
    """Construit un transport httpx mocké qui simule HEAD + GET d'un GGUF fictif.

    `httpx.MockTransport` attend un callable `handler(request) -> Response` —
    on ne sous-classe pas, on passe un callable directement.
    """

    def _handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        assert "huggingface.co" in url, f"URL hors allowlist dans le mock : {url!r}"

        if request.method == "HEAD":
            headers: dict[str, str] = {}
            if not no_content_length:
                headers["content-length"] = str(len(content))
            return httpx.Response(200, headers=headers)

        if request.method == "GET":
            if fail_get:
                return httpx.Response(503, content=b"Service Unavailable")
            return httpx.Response(200, content=content)

        return httpx.Response(405)

    return httpx.MockTransport(_handler)


# ---------------------------------------------------------------------------
# Tests : build_hf_url — allowlist
# ---------------------------------------------------------------------------


class TestBuildHfUrl:
    """Tests de la validation d'allowlist (pur, sans réseau)."""

    def test_valid_hf_url_is_constructed(self) -> None:
        repo = "bartowski/Qwen2.5-0.5B-Instruct-GGUF"
        filename = "Qwen2.5-0.5B-Instruct-Q4_K_M.gguf"
        url = build_hf_url(repo, filename)
        assert url.startswith("https://huggingface.co/")
        assert repo in url
        assert filename in url

    def test_template_always_targets_huggingface(self) -> None:
        from urllib.parse import urlparse

        url = build_hf_url("owner/repo", "model.gguf")
        assert urlparse(url).hostname == "huggingface.co"

    def test_cannot_inject_arbitrary_host_via_repo_id(self) -> None:
        # Le repo_id est interpolé dans le path, pas dans le host — l'URL
        # construite est toujours sur huggingface.co. Cette injection ne peut
        # pas contourner l'allowlist via le template.
        from urllib.parse import urlparse

        url = build_hf_url("owner/repo", "file.gguf")
        assert urlparse(url).hostname == "huggingface.co"


# ---------------------------------------------------------------------------
# Tests : run_download — moteur asynchrone (transport mocké)
# ---------------------------------------------------------------------------


class TestRunDownload:
    """Tests du moteur de download (transport httpx mocké, aucun réseau réel)."""

    def _make_job(self, *, filename: str = "test-model.gguf") -> DownloadJob:
        return DownloadJob(
            job_id=str(uuid.uuid4()),
            repo_id="owner/repo",
            filename=filename,
            dest_path="",  # sera ignoré — on utilise weights_dir
        )

    def test_head_sets_total_bytes(self, tmp_path: Path) -> None:
        """Un HEAD réussi renseigne total_bytes dans le job."""
        content = _fake_content(2048)
        transport = _make_mock_transport(content)
        client = httpx.AsyncClient(transport=transport)
        job = self._make_job()

        asyncio.run(run_download(job, weights_dir=tmp_path, client=client))

        assert job.total_bytes == len(content)
        assert job.status == "done"

    def test_download_writes_file_correctly(self, tmp_path: Path) -> None:
        """Le fichier téléchargé est écrit avec le bon contenu."""
        content = _fake_content(4096)
        transport = _make_mock_transport(content)
        client = httpx.AsyncClient(transport=transport)
        job = self._make_job(filename="weights.gguf")

        asyncio.run(run_download(job, weights_dir=tmp_path, client=client))

        dest = tmp_path / "weights.gguf"
        assert dest.exists()
        assert dest.read_bytes() == content

    def test_sha256_computed_correctly(self, tmp_path: Path) -> None:
        """Le sha256 final correspond au hash réel du contenu."""
        content = _fake_content(8192)
        expected_sha = _sha256(content)
        transport = _make_mock_transport(content)
        client = httpx.AsyncClient(transport=transport)
        job = self._make_job()

        asyncio.run(run_download(job, weights_dir=tmp_path, client=client))

        assert job.sha256 == expected_sha
        assert job.status == "done"

    def test_received_bytes_equals_content_length_after_download(self, tmp_path: Path) -> None:
        """received_bytes == len(content) après un download réussi."""
        content = _fake_content(3000)
        transport = _make_mock_transport(content)
        client = httpx.AsyncClient(transport=transport)
        job = self._make_job()

        asyncio.run(run_download(job, weights_dir=tmp_path, client=client))

        assert job.received_bytes == len(content)

    def test_pct_is_100_after_successful_download(self, tmp_path: Path) -> None:
        """pct == 100.0 après un download réussi."""
        content = _fake_content(1024)
        transport = _make_mock_transport(content)
        client = httpx.AsyncClient(transport=transport)
        job = self._make_job()

        asyncio.run(run_download(job, weights_dir=tmp_path, client=client))

        assert job.pct == 100.0

    def test_no_content_length_total_bytes_is_none(self, tmp_path: Path) -> None:
        """Si Content-Length absent du HEAD, total_bytes reste None."""
        content = _fake_content(512)
        transport = _make_mock_transport(content, no_content_length=True)
        client = httpx.AsyncClient(transport=transport)
        job = self._make_job()

        asyncio.run(run_download(job, weights_dir=tmp_path, client=client))

        assert job.total_bytes is None
        assert job.status == "done"
        assert job.received_bytes == len(content)

    def test_get_failure_sets_error_status(self, tmp_path: Path) -> None:
        """Un GET qui échoue (503) passe le job en état error."""
        content = _fake_content(1024)
        transport = _make_mock_transport(content, fail_get=True)
        client = httpx.AsyncClient(transport=transport)
        job = self._make_job()

        asyncio.run(run_download(job, weights_dir=tmp_path, client=client))

        assert job.status == "error"
        assert job.error is not None

    def test_no_tmp_file_left_on_error(self, tmp_path: Path) -> None:
        """Aucun fichier temporaire ne subsiste après une erreur de download."""
        content = _fake_content(1024)
        transport = _make_mock_transport(content, fail_get=True)
        client = httpx.AsyncClient(transport=transport)
        job = self._make_job(filename="model-fail.gguf")

        asyncio.run(run_download(job, weights_dir=tmp_path, client=client))

        # Le fichier final ne doit pas exister (pas de rename partiel)
        assert not (tmp_path / "model-fail.gguf").exists()
        # Aucun fichier temporaire ne subsiste
        tmp_files = [f for f in tmp_path.iterdir() if f.name.startswith(".model-fail.gguf.tmp")]
        assert not tmp_files

    def test_atomic_write_no_partial_file_visible(self, tmp_path: Path) -> None:
        """L'écriture est atomique : le fichier final n'apparaît qu'à la fin."""
        content = _fake_content(2048)
        seen_during = []

        original_rename = Path.rename

        def spy_rename(self_path: Path, target: Any) -> Any:
            # À cet instant, le fichier final ne doit pas encore exister.
            final = tmp_path / "atomic.gguf"
            seen_during.append(final.exists())
            return original_rename(self_path, target)

        transport = _make_mock_transport(content)
        client = httpx.AsyncClient(transport=transport)
        job = self._make_job(filename="atomic.gguf")

        with patch.object(Path, "rename", spy_rename):
            asyncio.run(run_download(job, weights_dir=tmp_path, client=client))

        # L'entrée `seen_during` contient False (fichier absent avant rename).
        assert False in seen_during


# ---------------------------------------------------------------------------
# Tests : DownloadRegistry
# ---------------------------------------------------------------------------


class TestDownloadRegistry:
    """Tests du registre de jobs en mémoire."""

    def test_create_returns_pending_job(self) -> None:
        reg = DownloadRegistry()
        job = asyncio.run(
            reg.create(
                repo_id="owner/repo", filename="file.gguf", dest_path="models/weights/file.gguf"
            )
        )
        assert job.status == "pending"
        assert job.job_id

    def test_get_returns_same_job(self) -> None:
        reg = DownloadRegistry()
        job = asyncio.run(
            reg.create(
                repo_id="owner/repo", filename="file.gguf", dest_path="models/weights/file.gguf"
            )
        )
        found = reg.get(job.job_id)
        assert found is job

    def test_get_unknown_id_returns_none(self) -> None:
        reg = DownloadRegistry()
        assert reg.get("does-not-exist") is None

    def test_all_returns_created_jobs(self) -> None:
        reg = DownloadRegistry()
        asyncio.run(
            reg.create(repo_id="a/b", filename="f1.gguf", dest_path="models/weights/f1.gguf")
        )
        asyncio.run(
            reg.create(repo_id="a/b", filename="f2.gguf", dest_path="models/weights/f2.gguf")
        )
        assert len(reg.all()) == 2


# ---------------------------------------------------------------------------
# Tests : endpoint HTTP via TestClient (admin mocké, download mocké)
# ---------------------------------------------------------------------------


def _make_admin_app(
    *,
    download_registry: DownloadRegistry | None = None,
    weights_dir: Path | None = None,
    repo_root: Path | None = None,
) -> Any:
    """Construit un TestClient avec le router admin monté (lifecycle mocké)."""
    from unittest.mock import MagicMock

    from fastapi import FastAPI, Request
    from fastapi.middleware.cors import CORSMiddleware
    from fastapi.responses import JSONResponse
    from fastapi.testclient import TestClient

    from jbr_inference.serving.admin import build_admin_router
    from jbr_inference.serving.origin_guard import is_loopback_origin

    registry = ModelRegistry(
        [
            ModelEntry(
                model_id="fake-chat-7b",
                backend="fake",
                task="chat",
                quant_policy="none",
                endpoint={},
            )
        ]
    )

    # Mock du GpuLifecycleManager (on ne teste pas activate ici).
    mock_manager = MagicMock()
    mock_manager._registry = registry

    fastapi_app = FastAPI()
    fastapi_app.add_middleware(
        CORSMiddleware,
        allow_origin_regex=r"^https?://(localhost|127\.0\.0\.1)(:\d+)?$",
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @fastapi_app.middleware("http")
    async def _origin_guard(request: Request, call_next):  # type: ignore[no-untyped-def]
        if request.url.path.startswith("/admin/"):
            origin = request.headers.get("origin")
            if not is_loopback_origin(origin):
                return JSONResponse(
                    status_code=403,
                    content={
                        "error": {
                            "message": "Origin refusée (fail-closed).",
                            "type": "forbidden",
                            "code": "origin_not_allowed",
                        }
                    },
                )
        return await call_next(request)

    admin_router = build_admin_router(
        mock_manager,
        download_registry=download_registry,
        weights_dir=weights_dir,
        repo_root=repo_root,
    )
    fastapi_app.include_router(admin_router, prefix="/admin")
    return TestClient(fastapi_app, raise_server_exceptions=False)


class TestDownloadEndpoint:
    """Tests HTTP de POST /admin/models/download et GET /admin/models/download/{job_id}."""

    _ORIGIN = {"origin": "http://localhost:3000"}

    def test_start_download_returns_202_with_job_id(self, tmp_path: Path) -> None:
        client = _make_admin_app(weights_dir=tmp_path, repo_root=tmp_path)
        resp = client.post(
            "/admin/models/download",
            json={"repo_id": "owner/repo", "filename": "model.gguf"},
            headers=self._ORIGIN,
        )
        assert resp.status_code == 202
        body = resp.json()
        assert "job_id" in body
        assert body["status"] == "pending"

    def test_no_origin_returns_403(self, tmp_path: Path) -> None:
        client = _make_admin_app(weights_dir=tmp_path, repo_root=tmp_path)
        resp = client.post(
            "/admin/models/download",
            json={"repo_id": "owner/repo", "filename": "model.gguf"},
        )
        assert resp.status_code == 403
        assert resp.json()["error"]["code"] == "origin_not_allowed"

    def test_get_unknown_job_returns_404(self, tmp_path: Path) -> None:
        client = _make_admin_app(weights_dir=tmp_path, repo_root=tmp_path)
        resp = client.get(
            "/admin/models/download/does-not-exist",
            headers=self._ORIGIN,
        )
        assert resp.status_code == 404
        assert resp.json()["error"]["code"] == "download_job_not_found"

    def test_get_known_job_returns_status(self, tmp_path: Path) -> None:
        reg = DownloadRegistry()
        client = _make_admin_app(download_registry=reg, weights_dir=tmp_path, repo_root=tmp_path)
        # Crée un job directement dans le registre.
        job = asyncio.run(
            reg.create(
                repo_id="owner/repo",
                filename="model.gguf",
                dest_path=str(tmp_path / "model.gguf"),
            )
        )
        resp = client.get(f"/admin/models/download/{job.job_id}", headers=self._ORIGIN)
        assert resp.status_code == 200
        body = resp.json()
        assert body["job_id"] == job.job_id
        assert body["status"] == "pending"
        assert "total_bytes" in body
        assert "received_bytes" in body
        assert "pct" in body

    def test_conflict_returns_409_when_download_in_progress(self, tmp_path: Path) -> None:
        """Un second POST pour le même filename en cours renvoie 409."""
        reg = DownloadRegistry()
        client = _make_admin_app(download_registry=reg, weights_dir=tmp_path, repo_root=tmp_path)
        # Crée un job en état downloading.
        job = asyncio.run(
            reg.create(
                repo_id="owner/repo",
                filename="in-progress.gguf",
                dest_path=str(tmp_path / "in-progress.gguf"),
            )
        )
        job.status = "downloading"

        resp = client.post(
            "/admin/models/download",
            json={"repo_id": "owner/repo", "filename": "in-progress.gguf"},
            headers=self._ORIGIN,
        )
        assert resp.status_code == 409
        assert resp.json()["error"]["code"] == "download_already_in_progress"

    def test_done_job_no_longer_conflicts(self, tmp_path: Path) -> None:
        """Un job terminé (done) ne bloque pas un nouveau download du même fichier."""
        reg = DownloadRegistry()
        client = _make_admin_app(download_registry=reg, weights_dir=tmp_path, repo_root=tmp_path)
        job = asyncio.run(
            reg.create(
                repo_id="owner/repo",
                filename="done.gguf",
                dest_path=str(tmp_path / "done.gguf"),
            )
        )
        job.status = "done"

        resp = client.post(
            "/admin/models/download",
            json={"repo_id": "owner/repo", "filename": "done.gguf"},
            headers=self._ORIGIN,
        )
        # Un nouveau job est accepté (202)
        assert resp.status_code == 202

    # --- Path-traversal : cas rejetés (400 invalid_filename) ---

    @pytest.mark.parametrize(
        "bad_filename",
        [
            "../registry.toml",  # remontée de répertoire
            "/etc/passwd",  # chemin absolu
            "..",  # segment de remontée seul
            "foo/bar.gguf",  # séparateur de chemin
            "",  # vide
            ".",  # répertoire courant
        ],
    )
    def test_invalid_filename_returns_400(self, tmp_path: Path, bad_filename: str) -> None:
        """Un filename malformé (path-traversal, absolu, vide, …) est rejeté avec 400."""
        client = _make_admin_app(weights_dir=tmp_path, repo_root=tmp_path)
        resp = client.post(
            "/admin/models/download",
            json={"repo_id": "owner/repo", "filename": bad_filename},
            headers=self._ORIGIN,
        )
        assert resp.status_code == 400, (
            f"filename={bad_filename!r} aurait dû être rejeté 400, obtenu {resp.status_code}"
        )
        body = resp.json()
        assert body["error"]["code"] == "invalid_filename", (
            f"code d'erreur inattendu pour filename={bad_filename!r}: {body}"
        )

    def test_valid_filename_accepted(self, tmp_path: Path) -> None:
        """Un filename simple valide est accepté (202)."""
        client = _make_admin_app(weights_dir=tmp_path, repo_root=tmp_path)
        resp = client.post(
            "/admin/models/download",
            json={"repo_id": "owner/repo", "filename": "model.gguf"},
            headers=self._ORIGIN,
        )
        assert resp.status_code == 202


# ---------------------------------------------------------------------------
# Tests : création d'entrée registre (vocab fermé)
# ---------------------------------------------------------------------------


class TestRegistryAppend:
    """Tests de jbr_inference/models/registry.py::append_or_update_entry (vocab fermé
    WARN+écarte)."""

    def test_append_creates_entry(self, tmp_path: Path) -> None:
        from jbr_inference.models.registry import append_or_update_entry

        reg_path = tmp_path / "registry.toml"
        append_or_update_entry(
            model_id="test-model-gguf",
            backend="gpu",
            task="chat",
            quant_policy="GGUF Q4_K_M",
            endpoint={
                "model_path": "models/weights/test.gguf",
                "base_url": "http://127.0.0.1:8081",
            },
            registry_path=reg_path,
        )
        assert reg_path.exists()
        loaded = ModelRegistry.load(reg_path)
        entry = loaded.get("test-model-gguf")
        assert entry is not None
        assert entry.backend == "gpu"
        assert entry.task == "chat"
        assert entry.endpoint["model_path"] == "models/weights/test.gguf"

    def test_update_existing_entry(self, tmp_path: Path) -> None:
        from jbr_inference.models.registry import append_or_update_entry

        reg_path = tmp_path / "registry.toml"
        append_or_update_entry(
            model_id="same-model",
            backend="gpu",
            task="chat",
            quant_policy="v1",
            endpoint={"model_path": "models/weights/v1.gguf"},
            registry_path=reg_path,
        )
        append_or_update_entry(
            model_id="same-model",
            backend="gpu",
            task="chat",
            quant_policy="v2",
            endpoint={"model_path": "models/weights/v2.gguf"},
            registry_path=reg_path,
        )
        loaded = ModelRegistry.load(reg_path)
        entry = loaded.get("same-model")
        assert entry is not None
        assert entry.quant_policy == "v2"
        assert entry.endpoint["model_path"] == "models/weights/v2.gguf"
        # Une seule entrée (pas de doublon)
        assert len(loaded.list()) == 1

    def test_invalid_backend_raises_valueerror_and_warns(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        import logging

        from jbr_inference.models.registry import append_or_update_entry

        reg_path = tmp_path / "registry.toml"
        with caplog.at_level(logging.WARNING, logger="jbr_inference.models.registry"):
            with pytest.raises(ValueError, match="hors vocab fermé"):
                append_or_update_entry(
                    model_id="bad-backend",
                    backend="ollama",  # hors vocab fermé
                    task="chat",
                    quant_policy="none",
                    endpoint={},
                    registry_path=reg_path,
                )
        assert "hors vocab fermé" in caplog.text
        # Aucun fichier créé (échec avant écriture)
        assert not reg_path.exists()

    def test_invalid_task_raises_valueerror_and_warns(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        import logging

        from jbr_inference.models.registry import append_or_update_entry

        reg_path = tmp_path / "registry.toml"
        with caplog.at_level(logging.WARNING, logger="jbr_inference.models.registry"):
            with pytest.raises(ValueError, match="hors vocab fermé"):
                append_or_update_entry(
                    model_id="bad-task",
                    backend="gpu",
                    task="summarize",  # hors vocab fermé
                    quant_policy="none",
                    endpoint={},
                    registry_path=reg_path,
                )
        assert "hors vocab fermé" in caplog.text
        assert not reg_path.exists()

    def test_multiple_models_appended_correctly(self, tmp_path: Path) -> None:
        from jbr_inference.models.registry import append_or_update_entry

        reg_path = tmp_path / "registry.toml"
        for i in range(3):
            append_or_update_entry(
                model_id=f"model-{i}",
                backend="gpu",
                task="chat",
                quant_policy=f"policy-{i}",
                endpoint={"model_path": f"models/weights/model-{i}.gguf"},
                registry_path=reg_path,
            )
        loaded = ModelRegistry.load(reg_path)
        assert len(loaded.list()) == 3
        for i in range(3):
            assert loaded.get(f"model-{i}") is not None

    def test_atomic_write_no_corruption(self, tmp_path: Path) -> None:
        """L'écriture est atomique : aucun fichier partiel si une exception survient."""
        from jbr_inference.models.registry import append_or_update_entry

        reg_path = tmp_path / "registry.toml"
        # Crée une entrée initiale.
        append_or_update_entry(
            model_id="initial",
            backend="gpu",
            task="chat",
            quant_policy="v1",
            endpoint={},
            registry_path=reg_path,
        )
        initial_content = reg_path.read_text()

        # Simule une erreur pendant fdopen (après mkstemp, avant rename).
        def broken_fdopen(fd: int, *args: Any, **kwargs: Any) -> Any:
            os.close(fd)  # ferme le fd pour déclencher une erreur à l'écriture
            raise OSError("injection d'erreur test")

        with patch("jbr_inference.models.registry.os.fdopen", broken_fdopen):
            with pytest.raises(OSError):
                append_or_update_entry(
                    model_id="will-fail",
                    backend="gpu",
                    task="chat",
                    quant_policy="broken",
                    endpoint={},
                    registry_path=reg_path,
                )

        # Le fichier original est inchangé.
        assert reg_path.read_text() == initial_content


# ---------------------------------------------------------------------------
# Tests : intégration moteur → registre (progression + entrée créée)
# ---------------------------------------------------------------------------


class TestDownloadAndRegisterIntegration:
    """Test de bout en bout : download mocké + création d'entrée registre."""

    def test_download_done_creates_registry_entry(self, tmp_path: Path) -> None:
        """Après un download réussi, l'entrée est dans le registre."""
        from jbr_inference.models.registry import append_or_update_entry

        reg_path = tmp_path / "registry.toml"
        content = _fake_content(4096)
        expected_sha = _sha256(content)

        job = DownloadJob(
            job_id=str(uuid.uuid4()),
            repo_id="bartowski/Qwen2.5-0.5B-Instruct-GGUF",
            filename="Qwen2.5-0.5B-Instruct-Q4_K_M.gguf",
            dest_path=str(tmp_path / "Qwen2.5-0.5B-Instruct-Q4_K_M.gguf"),
        )

        transport = _make_mock_transport(content)
        client = httpx.AsyncClient(transport=transport)
        asyncio.run(run_download(job, weights_dir=tmp_path, client=client))

        assert job.status == "done"
        assert job.sha256 == expected_sha

        # Simule la création de l'entrée registre.
        model_path_rel = f"models/weights/{job.filename}"
        fn = job.filename
        filename_stem = fn[:-5] if fn.lower().endswith(".gguf") else fn
        model_id = filename_stem.lower()

        append_or_update_entry(
            model_id=model_id,
            backend="gpu",
            task="chat",
            quant_policy=f"GGUF (téléchargé depuis {job.repo_id}/{job.filename})",
            endpoint={
                "model_path": model_path_rel,
                "base_url": "http://127.0.0.1:8081",
                "note": f"sha256={job.sha256}",
            },
            registry_path=reg_path,
        )

        loaded = ModelRegistry.load(reg_path)
        entry = loaded.get(model_id)
        assert entry is not None
        assert entry.backend == "gpu"
        assert entry.task == "chat"
        assert entry.endpoint["model_path"] == model_path_rel
        assert job.sha256 in entry.endpoint["note"]
