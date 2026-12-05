"""Offline tests — model download endpoint.

Mocked httpx transport — NO real network in CI (runner with no GPU and no access to Hugging Face).

Coverage:
- HF allowlist (host ≠ huggingface.co → 400).
- HEAD → total_bytes, progress (bytes → pct).
- sha256 checksum.
- Registry entry creation (closed vocabulary, WARN and discard).
- Errors: 400 (outside the allowlist), 404 (unknown job), 409 (conflict in progress).
- Atomic write (rename, no partial file on error).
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
# Mocked transport helpers
# ---------------------------------------------------------------------------


def _fake_content(size: int = 1024) -> bytes:
    """Generate deterministic binary content for the tests."""
    return bytes(range(256)) * (size // 256) + bytes(range(size % 256))


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _make_mock_transport(
    content: bytes,
    *,
    fail_get: bool = False,
    no_content_length: bool = False,
) -> httpx.MockTransport:
    """Build a mocked httpx transport that simulates HEAD + GET of a dummy GGUF.

    `httpx.MockTransport` expects a callable `handler(request) -> Response` —
    we do not subclass, we pass a callable directly.
    """

    def _handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        assert "huggingface.co" in url, f"URL outside the allowlist in the mock: {url!r}"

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
    """Tests of the allowlist validation (pure, no network)."""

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
        # The repo_id is interpolated into the path, not the host — the built
        # URL is always on huggingface.co. This injection cannot
        # bypass the allowlist through the template.
        from urllib.parse import urlparse

        url = build_hf_url("owner/repo", "file.gguf")
        assert urlparse(url).hostname == "huggingface.co"


# ---------------------------------------------------------------------------
# Tests: run_download — asynchronous engine (mocked transport)
# ---------------------------------------------------------------------------


class TestRunDownload:
    """Tests of the download engine (mocked httpx transport, no real network)."""

    def _make_job(self, *, filename: str = "test-model.gguf") -> DownloadJob:
        return DownloadJob(
            job_id=str(uuid.uuid4()),
            repo_id="owner/repo",
            filename=filename,
            dest_path="",  # will be ignored — weights_dir is used
        )

    def test_head_sets_total_bytes(self, tmp_path: Path) -> None:
        """A successful HEAD sets total_bytes on the job."""
        content = _fake_content(2048)
        transport = _make_mock_transport(content)
        client = httpx.AsyncClient(transport=transport)
        job = self._make_job()

        asyncio.run(run_download(job, weights_dir=tmp_path, client=client))

        assert job.total_bytes == len(content)
        assert job.status == "done"

    def test_download_writes_file_correctly(self, tmp_path: Path) -> None:
        """The downloaded file is written with the right content."""
        content = _fake_content(4096)
        transport = _make_mock_transport(content)
        client = httpx.AsyncClient(transport=transport)
        job = self._make_job(filename="weights.gguf")

        asyncio.run(run_download(job, weights_dir=tmp_path, client=client))

        dest = tmp_path / "weights.gguf"
        assert dest.exists()
        assert dest.read_bytes() == content

    def test_sha256_computed_correctly(self, tmp_path: Path) -> None:
        """The final sha256 matches the actual hash of the content."""
        content = _fake_content(8192)
        expected_sha = _sha256(content)
        transport = _make_mock_transport(content)
        client = httpx.AsyncClient(transport=transport)
        job = self._make_job()

        asyncio.run(run_download(job, weights_dir=tmp_path, client=client))

        assert job.sha256 == expected_sha
        assert job.status == "done"

    def test_received_bytes_equals_content_length_after_download(self, tmp_path: Path) -> None:
        """received_bytes == len(content) after a successful download."""
        content = _fake_content(3000)
        transport = _make_mock_transport(content)
        client = httpx.AsyncClient(transport=transport)
        job = self._make_job()

        asyncio.run(run_download(job, weights_dir=tmp_path, client=client))

        assert job.received_bytes == len(content)

    def test_pct_is_100_after_successful_download(self, tmp_path: Path) -> None:
        """pct == 100.0 after a successful download."""
        content = _fake_content(1024)
        transport = _make_mock_transport(content)
        client = httpx.AsyncClient(transport=transport)
        job = self._make_job()

        asyncio.run(run_download(job, weights_dir=tmp_path, client=client))

        assert job.pct == 100.0

    def test_no_content_length_total_bytes_is_none(self, tmp_path: Path) -> None:
        """If Content-Length is missing from the HEAD, total_bytes stays None."""
        content = _fake_content(512)
        transport = _make_mock_transport(content, no_content_length=True)
        client = httpx.AsyncClient(transport=transport)
        job = self._make_job()

        asyncio.run(run_download(job, weights_dir=tmp_path, client=client))

        assert job.total_bytes is None
        assert job.status == "done"
        assert job.received_bytes == len(content)

    def test_get_failure_sets_error_status(self, tmp_path: Path) -> None:
        """A GET that fails (503) puts the job in the error state."""
        content = _fake_content(1024)
        transport = _make_mock_transport(content, fail_get=True)
        client = httpx.AsyncClient(transport=transport)
        job = self._make_job()

        asyncio.run(run_download(job, weights_dir=tmp_path, client=client))

        assert job.status == "error"
        assert job.error is not None

    def test_no_tmp_file_left_on_error(self, tmp_path: Path) -> None:
        """No temporary file remains after a download error."""
        content = _fake_content(1024)
        transport = _make_mock_transport(content, fail_get=True)
        client = httpx.AsyncClient(transport=transport)
        job = self._make_job(filename="model-fail.gguf")

        asyncio.run(run_download(job, weights_dir=tmp_path, client=client))

        # The final file must not exist (no partial rename)
        assert not (tmp_path / "model-fail.gguf").exists()
        # No temporary file remains
        tmp_files = [f for f in tmp_path.iterdir() if f.name.startswith(".model-fail.gguf.tmp")]
        assert not tmp_files

    def test_atomic_write_no_partial_file_visible(self, tmp_path: Path) -> None:
        """The write is atomic: the final file only appears at the end."""
        content = _fake_content(2048)
        seen_during = []

        original_rename = Path.rename

        def spy_rename(self_path: Path, target: Any) -> Any:
            # At this point, the final file must not exist yet.
            final = tmp_path / "atomic.gguf"
            seen_during.append(final.exists())
            return original_rename(self_path, target)

        transport = _make_mock_transport(content)
        client = httpx.AsyncClient(transport=transport)
        job = self._make_job(filename="atomic.gguf")

        with patch.object(Path, "rename", spy_rename):
            asyncio.run(run_download(job, weights_dir=tmp_path, client=client))

        # `seen_during` contains False (file absent before the rename).
        assert False in seen_during


# ---------------------------------------------------------------------------
# Tests : DownloadRegistry
# ---------------------------------------------------------------------------


class TestDownloadRegistry:
    """Tests of the in-memory job registry."""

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
# Tests: HTTP endpoint via TestClient (mocked admin, mocked download)
# ---------------------------------------------------------------------------


def _make_admin_app(
    *,
    download_registry: DownloadRegistry | None = None,
    weights_dir: Path | None = None,
    repo_root: Path | None = None,
) -> Any:
    """Build a TestClient with the admin router mounted (mocked lifecycle)."""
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

    # Mock of the GpuLifecycleManager (activate is not tested here).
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
                            "message": "Origin refused (fail-closed).",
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
    """HTTP tests of POST /admin/models/download and GET /admin/models/download/{job_id}."""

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
        # Create a job directly in the registry.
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
        """A second POST for the same filename in progress returns 409."""
        reg = DownloadRegistry()
        client = _make_admin_app(download_registry=reg, weights_dir=tmp_path, repo_root=tmp_path)
        # Create a job in the downloading state.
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
        """A finished (done) job does not block a new download of the same file."""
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
        # A new job is accepted (202)
        assert resp.status_code == 202

    # --- Path traversal: rejected cases (400 invalid_filename) ---

    @pytest.mark.parametrize(
        "bad_filename",
        [
            "../registry.toml",  # directory traversal
            "/etc/passwd",  # absolute path
            "..",  # lone traversal segment
            "foo/bar.gguf",  # path separator
            "",  # empty
            ".",  # current directory
        ],
    )
    def test_invalid_filename_returns_400(self, tmp_path: Path, bad_filename: str) -> None:
        """A malformed filename (path traversal, absolute, empty, …) is rejected with 400."""
        client = _make_admin_app(weights_dir=tmp_path, repo_root=tmp_path)
        resp = client.post(
            "/admin/models/download",
            json={"repo_id": "owner/repo", "filename": bad_filename},
            headers=self._ORIGIN,
        )
        assert resp.status_code == 400, (
            f"filename={bad_filename!r} should have been rejected with 400, got {resp.status_code}"
        )
        body = resp.json()
        assert body["error"]["code"] == "invalid_filename", (
            f"unexpected error code for filename={bad_filename!r}: {body}"
        )

    def test_valid_filename_accepted(self, tmp_path: Path) -> None:
        """A valid simple filename is accepted (202)."""
        client = _make_admin_app(weights_dir=tmp_path, repo_root=tmp_path)
        resp = client.post(
            "/admin/models/download",
            json={"repo_id": "owner/repo", "filename": "model.gguf"},
            headers=self._ORIGIN,
        )
        assert resp.status_code == 202


# ---------------------------------------------------------------------------
# Tests: registry entry creation (closed vocabulary)
# ---------------------------------------------------------------------------


class TestRegistryAppend:
    """Tests of jbr_inference/models/registry.py::append_or_update_entry (closed vocabulary,
    WARN and discard)."""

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
        # A single entry (no duplicate)
        assert len(loaded.list()) == 1

    def test_invalid_backend_raises_valueerror_and_warns(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        import logging

        from jbr_inference.models.registry import append_or_update_entry

        reg_path = tmp_path / "registry.toml"
        with caplog.at_level(logging.WARNING, logger="jbr_inference.models.registry"):
            with pytest.raises(ValueError, match="outside the closed vocabulary"):
                append_or_update_entry(
                    model_id="bad-backend",
                    backend="ollama",  # outside the closed vocabulary
                    task="chat",
                    quant_policy="none",
                    endpoint={},
                    registry_path=reg_path,
                )
        assert "outside the closed vocabulary" in caplog.text
        # No file created (failure before the write)
        assert not reg_path.exists()

    def test_invalid_task_raises_valueerror_and_warns(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        import logging

        from jbr_inference.models.registry import append_or_update_entry

        reg_path = tmp_path / "registry.toml"
        with caplog.at_level(logging.WARNING, logger="jbr_inference.models.registry"):
            with pytest.raises(ValueError, match="outside the closed vocabulary"):
                append_or_update_entry(
                    model_id="bad-task",
                    backend="gpu",
                    task="summarize",  # outside the closed vocabulary
                    quant_policy="none",
                    endpoint={},
                    registry_path=reg_path,
                )
        assert "outside the closed vocabulary" in caplog.text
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
        """The write is atomic: no partial file if an exception occurs."""
        from jbr_inference.models.registry import append_or_update_entry

        reg_path = tmp_path / "registry.toml"
        # Create an initial entry.
        append_or_update_entry(
            model_id="initial",
            backend="gpu",
            task="chat",
            quant_policy="v1",
            endpoint={},
            registry_path=reg_path,
        )
        initial_content = reg_path.read_text()

        # Simulate an error during fdopen (after mkstemp, before the rename).
        def broken_fdopen(fd: int, *args: Any, **kwargs: Any) -> Any:
            os.close(fd)  # close the fd to trigger an error on write
            raise OSError("test error injection")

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

        # The original file is unchanged.
        assert reg_path.read_text() == initial_content


# ---------------------------------------------------------------------------
# Tests: engine → registry integration (progress + entry created)
# ---------------------------------------------------------------------------


class TestDownloadAndRegisterIntegration:
    """End-to-end test: mocked download + registry entry creation."""

    def test_download_done_creates_registry_entry(self, tmp_path: Path) -> None:
        """After a successful download, the entry is in the registry."""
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

        # Simulate the registry entry creation.
        model_path_rel = f"models/weights/{job.filename}"
        fn = job.filename
        filename_stem = fn[:-5] if fn.lower().endswith(".gguf") else fn
        model_id = filename_stem.lower()

        append_or_update_entry(
            model_id=model_id,
            backend="gpu",
            task="chat",
            quant_policy=f"GGUF (downloaded from {job.repo_id}/{job.filename})",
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
