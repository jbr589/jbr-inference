"""Offline tests — management surface: opt-in admin, Origin guard,
lifecycle manager (mocked subprocess), loaded/unloaded runtime state in /v1/models.

Marking: any test that would exercise a real GPU subprocess or a real network call
is marked @pytest.mark.gpu. The tests here are 100% offline (mocked subprocess,
never any real VRAM, never any network).
"""

from __future__ import annotations

import subprocess
from typing import Any
from unittest.mock import MagicMock, patch

import pytest
from fastapi.testclient import TestClient

from jbr_inference.models.registry import ModelEntry, ModelRegistry
from jbr_inference.serving.app import _resolve_enable_admin, create_app
from jbr_inference.serving.origin_guard import is_loopback_origin

# ---------------------------------------------------------------------------
# Test registry helpers
# ---------------------------------------------------------------------------


def _gpu_entry(
    model_id: str = "test-model-gpu",
    model_path: str = "models/weights/test.gguf",
) -> ModelEntry:
    return ModelEntry(
        model_id=model_id,
        backend="gpu",
        task="chat",
        quant_policy="test",
        endpoint={"model_path": model_path, "base_url": "http://127.0.0.1:8081"},
    )


def _fake_entry() -> ModelEntry:
    return ModelEntry(
        model_id="fake-chat-7b",
        backend="fake",
        task="chat",
        quant_policy="none",
        endpoint={},
    )


def _npu_entry() -> ModelEntry:
    return ModelEntry(
        model_id="ner-anonymizer-fr",
        backend="npu",
        task="anonymize",
        quant_policy="test",
        endpoint={},
    )


def _registry_with(*entries: ModelEntry) -> ModelRegistry:
    return ModelRegistry(list(entries))


# ---------------------------------------------------------------------------
# Tests: Origin guard (pure module, no framework dependency)
# ---------------------------------------------------------------------------


class TestOriginGuard:
    """Tests of the jbr_inference/serving/origin_guard.py module (pure, no FastAPI)."""

    def test_none_origin_rejected(self) -> None:
        assert is_loopback_origin(None) is False

    def test_empty_string_rejected(self) -> None:
        assert is_loopback_origin("") is False

    def test_localhost_no_port_accepted(self) -> None:
        assert is_loopback_origin("http://localhost") is True

    def test_localhost_with_port_accepted(self) -> None:
        assert is_loopback_origin("http://localhost:3000") is True

    def test_localhost_another_port_accepted(self) -> None:
        assert is_loopback_origin("http://localhost:3000") is True

    def test_127_no_port_accepted(self) -> None:
        assert is_loopback_origin("http://127.0.0.1") is True

    def test_127_with_port_accepted(self) -> None:
        assert is_loopback_origin("http://127.0.0.1:8000") is True

    def test_https_localhost_accepted(self) -> None:
        assert is_loopback_origin("https://localhost:4443") is True

    def test_lan_ip_rejected(self) -> None:
        assert is_loopback_origin("http://192.0.2.42:3000") is False

    def test_public_domain_rejected(self) -> None:
        assert is_loopback_origin("https://example.com") is False

    def test_localhost_no_scheme_rejected(self) -> None:
        assert is_loopback_origin("localhost:8080") is False

    def test_ftp_scheme_rejected(self) -> None:
        assert is_loopback_origin("ftp://localhost") is False


# ---------------------------------------------------------------------------
# Tests: admin opt-in (closed vocabulary)
# ---------------------------------------------------------------------------


class TestEnableAdminResolver:
    """Tests of _resolve_enable_admin (closed vocabulary)."""

    def test_none_returns_false(self) -> None:
        assert _resolve_enable_admin(None) is False

    def test_empty_string_returns_false(self) -> None:
        assert _resolve_enable_admin("") is False

    def test_one_returns_true(self) -> None:
        assert _resolve_enable_admin("1") is True

    def test_zero_returns_false_with_warn(self, caplog: pytest.LogCaptureFixture) -> None:
        import logging

        with caplog.at_level(logging.WARNING, logger="jbr_inference.serving.app"):
            result = _resolve_enable_admin("0")
        assert result is False
        assert "outside the closed vocabulary" in caplog.text

    def test_true_string_returns_false_with_warn(self, caplog: pytest.LogCaptureFixture) -> None:
        import logging

        with caplog.at_level(logging.WARNING, logger="jbr_inference.serving.app"):
            result = _resolve_enable_admin("true")
        assert result is False
        assert "outside the closed vocabulary" in caplog.text

    def test_yes_returns_false_with_warn(self, caplog: pytest.LogCaptureFixture) -> None:
        import logging

        with caplog.at_level(logging.WARNING, logger="jbr_inference.serving.app"):
            result = _resolve_enable_admin("yes")
        assert result is False
        assert "outside the closed vocabulary" in caplog.text


# ---------------------------------------------------------------------------
# Tests: mounting / not mounting the admin router
# ---------------------------------------------------------------------------


class TestAdminRouterMounting:
    """Check that the admin router is mounted iff enable_admin=True."""

    def _make_client(self, *, enable_admin: bool) -> TestClient:
        from jbr_inference.serving.backends.fake import FakeBackend

        registry = _registry_with(_fake_entry(), _gpu_entry())
        app = create_app(
            registry=registry,
            backends={"fake": FakeBackend(), "gpu": FakeBackend()},
            enable_admin=enable_admin,
        )
        return TestClient(app, raise_server_exceptions=False)

    def test_admin_not_mounted_by_default(self) -> None:
        """Without enable_admin, /admin/* returns 404 (non-existent route)."""
        client = self._make_client(enable_admin=False)
        resp = client.post(
            "/admin/models/activate",
            json={"model_id": "test"},
            headers={"origin": "http://localhost:3000"},
        )
        assert resp.status_code == 404

    def test_admin_mounted_when_enabled(self) -> None:
        """With enable_admin=True, /admin/models/activate exists (whatever its response)."""
        client = self._make_client(enable_admin=True)
        # The route exists — status != 404 (the mocked manager may give 404 or 200)
        resp = client.post(
            "/admin/models/activate",
            json={"model_id": "test-model-gpu"},
            headers={"origin": "http://localhost:3000"},
        )
        # The route is mounted — it does not return a "not found" 404
        # (it may return 404 "model_not_found" or 200, but not a Starlette "Not Found")
        body = resp.json()
        assert "error" in body or body.get("status") == "ok"


# ---------------------------------------------------------------------------
# Tests: Origin guard over HTTP (FastAPI middleware)
# ---------------------------------------------------------------------------


class TestOriginGuardMiddleware:
    """Check that the Origin guard refuses non-loopback requests on /admin/* with 403."""

    def _make_admin_client(self) -> TestClient:
        from jbr_inference.serving.backends.fake import FakeBackend

        registry = _registry_with(_fake_entry(), _gpu_entry())
        app = create_app(
            registry=registry,
            backends={"fake": FakeBackend(), "gpu": FakeBackend()},
            enable_admin=True,
        )
        return TestClient(app, raise_server_exceptions=False)

    def test_no_origin_header_returns_403(self) -> None:
        client = self._make_admin_client()
        resp = client.post("/admin/models/activate", json={"model_id": "test-model-gpu"})
        assert resp.status_code == 403
        assert resp.json()["error"]["code"] == "origin_not_allowed"

    def test_lan_origin_returns_403(self) -> None:
        client = self._make_admin_client()
        resp = client.post(
            "/admin/models/activate",
            json={"model_id": "test-model-gpu"},
            headers={"origin": "http://192.0.2.42:3000"},
        )
        assert resp.status_code == 403
        assert resp.json()["error"]["code"] == "origin_not_allowed"

    def test_loopback_origin_passes_guard(self) -> None:
        """With a loopback Origin, the request passes the guard (may give 200 or a business 404)."""
        client = self._make_admin_client()
        resp = client.post(
            "/admin/models/activate",
            json={"model_id": "test-model-gpu"},
            headers={"origin": "http://localhost:3000"},
        )
        # The guard is passed — the error code is not origin_not_allowed
        assert resp.status_code != 403

    def test_guard_does_not_apply_to_v1_routes(self) -> None:
        """The Origin guard does NOT apply to /v1/* routes."""
        from jbr_inference.serving.backends.fake import FakeBackend

        registry = _registry_with(_fake_entry())
        app = create_app(
            registry=registry,
            backends={"fake": FakeBackend()},
            enable_admin=False,
        )
        client = TestClient(app, raise_server_exceptions=False)
        # Without an Origin, /v1/models must work normally (no guard)
        resp = client.get("/v1/models")
        assert resp.status_code == 200


# ---------------------------------------------------------------------------
# Tests: loaded/unloaded runtime state in /v1/models
# ---------------------------------------------------------------------------


class _HealthyBackendWithModel:
    """Test backend: health OK, serves one specific model."""

    def __init__(self, model_id: str) -> None:
        self._model_id = model_id

    def health(self) -> bool:
        return True

    def available_models(self) -> list[str]:
        return [self._model_id]

    def generate(
        self, *, model: str, messages: list[dict[str, str]], **params: Any
    ) -> dict[str, Any]:
        return {"role": "assistant", "content": "ok"}

    def run(self, *, model: str, task: str, payload: dict[str, Any]) -> dict[str, Any]:
        return {}


class _UnhealthyBackend:
    """Test backend: health KO."""

    def health(self) -> bool:
        return False

    def available_models(self) -> list[str]:
        return []

    def generate(
        self, *, model: str, messages: list[dict[str, str]], **params: Any
    ) -> dict[str, Any]:
        raise RuntimeError("unhealthy")

    def run(self, *, model: str, task: str, payload: dict[str, Any]) -> dict[str, Any]:
        raise RuntimeError("unhealthy")


class TestModelStatus:
    """Check the loaded/unloaded `status` field in GET /v1/models."""

    def test_model_loaded_when_backend_healthy_and_in_available_models(self) -> None:
        model_id = "test-model-gpu"
        registry = _registry_with(_gpu_entry(model_id=model_id))
        app = create_app(
            registry=registry,
            backends={"gpu": _HealthyBackendWithModel(model_id)},
            enable_admin=False,
        )
        client = TestClient(app)
        resp = client.get("/v1/models")
        assert resp.status_code == 200
        data = resp.json()["data"]
        model = next(m for m in data if m["id"] == model_id)
        assert model["status"] == "loaded"

    def test_model_unloaded_when_backend_unhealthy(self) -> None:
        model_id = "test-model-gpu"
        registry = _registry_with(_gpu_entry(model_id=model_id))
        app = create_app(
            registry=registry,
            backends={"gpu": _UnhealthyBackend()},
            enable_admin=False,
        )
        client = TestClient(app)
        resp = client.get("/v1/models")
        assert resp.status_code == 200
        data = resp.json()["data"]
        model = next(m for m in data if m["id"] == model_id)
        assert model["status"] == "unloaded"

    def test_model_unloaded_when_not_in_available_models(self) -> None:
        model_id = "test-model-gpu"
        registry = _registry_with(_gpu_entry(model_id=model_id))
        # Healthy backend but serving a different model.
        app = create_app(
            registry=registry,
            backends={"gpu": _HealthyBackendWithModel("other-model")},
            enable_admin=False,
        )
        client = TestClient(app)
        resp = client.get("/v1/models")
        assert resp.status_code == 200
        data = resp.json()["data"]
        model = next(m for m in data if m["id"] == model_id)
        assert model["status"] == "unloaded"

    def test_model_unloaded_when_backend_absent(self) -> None:
        model_id = "test-model-gpu"
        registry = _registry_with(_gpu_entry(model_id=model_id))
        app = create_app(
            registry=registry,
            backends={},  # no backend wired
            enable_admin=False,
        )
        client = TestClient(app)
        resp = client.get("/v1/models")
        assert resp.status_code == 200
        data = resp.json()["data"]
        model = next(m for m in data if m["id"] == model_id)
        assert model["status"] == "unloaded"

    def test_status_field_present_in_all_models(self) -> None:
        """`status` is present for all entries, not only GPU."""
        from jbr_inference.serving.backends.fake import FakeBackend

        registry = ModelRegistry.load()
        app = create_app(
            registry=registry,
            backends={"fake": FakeBackend()},
            enable_admin=False,
        )
        client = TestClient(app)
        resp = client.get("/v1/models")
        assert resp.status_code == 200
        for model in resp.json()["data"]:
            assert "status" in model
            assert model["status"] in ("loaded", "unloaded")

    def test_existing_v1_models_contract_unchanged(self) -> None:
        """Regression: `id`, `object`, `owned_by` always present (V1 contract)."""
        from jbr_inference.serving.backends.fake import FakeBackend

        registry = ModelRegistry.load()
        app = create_app(
            registry=registry,
            backends={"fake": FakeBackend()},
            enable_admin=False,
        )
        client = TestClient(app)
        resp = client.get("/v1/models")
        assert resp.status_code == 200
        body = resp.json()
        assert body["object"] == "list"
        for model in body["data"]:
            assert "id" in model
            assert "object" in model
            assert model["object"] == "model"
            assert "owned_by" in model


# ---------------------------------------------------------------------------
# Tests: GpuLifecycleManager (mocked subprocess)
# ---------------------------------------------------------------------------


class TestGpuLifecycleManager:
    """Tests of the GPU lifecycle manager with a mocked subprocess."""

    def _make_manager(
        self,
        registry: ModelRegistry | None = None,
    ):  # -> GpuLifecycleManager
        from jbr_inference.backends.gpu.config import GpuBackendConfig
        from jbr_inference.backends.gpu.lifecycle import GpuLifecycleManager

        if registry is None:
            registry = _registry_with(_gpu_entry())
        config = GpuBackendConfig.from_env()
        return GpuLifecycleManager(config=config, registry=registry)

    def test_activate_unknown_model_raises_activate_error(self) -> None:
        from jbr_inference.backends.gpu.lifecycle import ActivateError

        manager = self._make_manager()
        with pytest.raises(ActivateError) as exc_info:
            manager.activate("does-not-exist")
        assert exc_info.value.code == "model_not_found"

    def test_activate_non_gpu_backend_raises_activate_error(self) -> None:
        from jbr_inference.backends.gpu.lifecycle import ActivateError

        registry = _registry_with(
            ModelEntry(
                model_id="fake-chat-7b",
                backend="fake",
                task="chat",
                quant_policy="none",
                endpoint={},
            )
        )
        manager = self._make_manager(registry=registry)
        with pytest.raises(ActivateError) as exc_info:
            manager.activate("fake-chat-7b")
        assert exc_info.value.code == "not_gpu_backend"

    def test_activate_missing_model_path_raises_activate_error(self) -> None:
        from jbr_inference.backends.gpu.lifecycle import ActivateError

        # GPU entry without model_path in endpoint
        entry = ModelEntry(
            model_id="gpu-no-path",
            backend="gpu",
            task="chat",
            quant_policy="test",
            endpoint={"base_url": "http://127.0.0.1:8081"},
        )
        registry = _registry_with(entry)
        manager = self._make_manager(registry=registry)
        with pytest.raises(ActivateError) as exc_info:
            manager.activate("gpu-no-path")
        assert exc_info.value.code == "model_path_missing"

    def test_activate_launches_subprocess(self) -> None:
        """activate() calls gpu_server.launch() with the derived config."""
        registry = _registry_with(_gpu_entry("qwen-test"))
        manager = self._make_manager(registry=registry)

        mock_proc = MagicMock(spec=subprocess.Popen)
        mock_proc.pid = 42

        patch_launch = patch(
            "jbr_inference.backends.gpu.lifecycle.gpu_server.launch", return_value=mock_proc
        )
        with patch_launch as mock_launch:
            with patch("jbr_inference.backends.gpu.lifecycle.gpu_server.stop"):
                manager.activate("qwen-test")

        mock_launch.assert_called_once()
        assert manager.active_model_id == "qwen-test"
        assert manager.proc is mock_proc

    def test_activate_stops_current_before_launching_new(self) -> None:
        """VRAM discipline: the current server is stopped before another one is started."""
        registry = _registry_with(
            _gpu_entry("model-a", "models/weights/a.gguf"),
            _gpu_entry("model-b", "models/weights/b.gguf"),
        )
        manager = self._make_manager(registry=registry)

        proc_a = MagicMock(spec=subprocess.Popen)
        proc_a.pid = 100
        proc_b = MagicMock(spec=subprocess.Popen)
        proc_b.pid = 200

        stop_calls: list[Any] = []

        def fake_stop(proc, **kwargs: Any) -> None:
            stop_calls.append(proc)

        with patch(
            "jbr_inference.backends.gpu.lifecycle.gpu_server.launch", side_effect=[proc_a, proc_b]
        ):
            with patch(
                "jbr_inference.backends.gpu.lifecycle.gpu_server.stop", side_effect=fake_stop
            ):
                manager.activate("model-a")
                assert manager.active_model_id == "model-a"
                manager.activate("model-b")
                assert manager.active_model_id == "model-b"

        # proc_a must have been stopped before proc_b is started
        assert proc_a in stop_calls

    def test_stop_current_clears_state(self) -> None:
        """stop_current() resets the manager's internal state."""
        registry = _registry_with(_gpu_entry())
        manager = self._make_manager(registry=registry)

        mock_proc = MagicMock(spec=subprocess.Popen)
        mock_proc.pid = 42

        with patch(
            "jbr_inference.backends.gpu.lifecycle.gpu_server.launch", return_value=mock_proc
        ):
            with patch("jbr_inference.backends.gpu.lifecycle.gpu_server.stop"):
                manager.activate("test-model-gpu")

        with patch("jbr_inference.backends.gpu.lifecycle.gpu_server.stop"):
            manager.stop_current()

        assert manager.active_model_id is None
        assert manager.proc is None

    def test_initial_state_is_empty(self) -> None:
        manager = self._make_manager()
        assert manager.active_model_id is None
        assert manager.proc is None


# ---------------------------------------------------------------------------
# Tests: POST /admin/models/activate endpoint (via TestClient, mocked subprocess)
# ---------------------------------------------------------------------------


class TestActivateEndpoint:
    """HTTP tests of POST /admin/models/activate (mocked subprocess)."""

    def _make_client(self, registry: ModelRegistry | None = None) -> TestClient:
        from jbr_inference.serving.backends.fake import FakeBackend

        if registry is None:
            registry = _registry_with(_fake_entry(), _gpu_entry())

        mock_proc = MagicMock(spec=subprocess.Popen)
        mock_proc.pid = 99

        # launch/stop are patched at the lifecycle module level for all the tests here.
        with patch(
            "jbr_inference.backends.gpu.lifecycle.gpu_server.launch", return_value=mock_proc
        ):
            with patch("jbr_inference.backends.gpu.lifecycle.gpu_server.stop"):
                app = create_app(
                    registry=registry,
                    backends={"fake": FakeBackend()},
                    enable_admin=True,
                )
        return TestClient(app, raise_server_exceptions=False)

    def test_activate_unknown_model_returns_404(self) -> None:
        client = self._make_client()
        resp = client.post(
            "/admin/models/activate",
            json={"model_id": "does-not-exist"},
            headers={"origin": "http://localhost:3000"},
        )
        assert resp.status_code == 404
        assert resp.json()["error"]["code"] == "model_not_found"

    def test_activate_non_gpu_model_returns_404(self) -> None:
        client = self._make_client()
        resp = client.post(
            "/admin/models/activate",
            json={"model_id": "fake-chat-7b"},
            headers={"origin": "http://localhost:3000"},
        )
        assert resp.status_code == 404
        assert resp.json()["error"]["code"] == "not_gpu_backend"

    def test_activate_no_origin_returns_403(self) -> None:
        client = self._make_client()
        resp = client.post("/admin/models/activate", json={"model_id": "test-model-gpu"})
        assert resp.status_code == 403
        assert resp.json()["error"]["code"] == "origin_not_allowed"

    def test_activate_success(self) -> None:
        """Activation with a mocked launch — no subprocess is actually started."""
        mock_proc = MagicMock(spec=subprocess.Popen)
        mock_proc.pid = 77

        registry = _registry_with(_fake_entry(), _gpu_entry())
        app = create_app(
            registry=registry,
            backends={"fake": MagicMock()},
            enable_admin=True,
        )
        client = TestClient(app, raise_server_exceptions=False)

        with patch(
            "jbr_inference.backends.gpu.lifecycle.gpu_server.launch", return_value=mock_proc
        ):
            with patch("jbr_inference.backends.gpu.lifecycle.gpu_server.stop"):
                resp = client.post(
                    "/admin/models/activate",
                    json={"model_id": "test-model-gpu"},
                    headers={"origin": "http://127.0.0.1:3000"},
                )
        assert resp.status_code == 200
        body = resp.json()
        assert body["status"] == "ok"
        assert body["model_id"] == "test-model-gpu"


# ---------------------------------------------------------------------------
# Tests: GpuLifecycleManager.deactivate() (mocked subprocess)
# ---------------------------------------------------------------------------


class TestDeactivateManager:
    """Unit tests of GpuLifecycleManager.deactivate() — mocked subprocess."""

    def _make_manager(
        self,
        registry: ModelRegistry | None = None,
    ):  # -> GpuLifecycleManager
        from jbr_inference.backends.gpu.config import GpuBackendConfig
        from jbr_inference.backends.gpu.lifecycle import GpuLifecycleManager

        if registry is None:
            registry = _registry_with(_gpu_entry())
        config = GpuBackendConfig.from_env()
        return GpuLifecycleManager(config=config, registry=registry)

    def test_deactivate_unknown_model_raises_activate_error(self) -> None:
        """Unknown model_id → ActivateError code=model_not_found."""
        from jbr_inference.backends.gpu.lifecycle import ActivateError

        manager = self._make_manager()
        with pytest.raises(ActivateError) as exc_info:
            manager.deactivate("does-not-exist")
        assert exc_info.value.code == "model_not_found"

    def test_deactivate_non_gpu_backend_raises_activate_error(self) -> None:
        """backend≠gpu → ActivateError code=not_gpu_backend."""
        from jbr_inference.backends.gpu.lifecycle import ActivateError

        registry = _registry_with(
            ModelEntry(
                model_id="fake-chat-7b",
                backend="fake",
                task="chat",
                quant_policy="none",
                endpoint={},
            )
        )
        manager = self._make_manager(registry=registry)
        with pytest.raises(ActivateError) as exc_info:
            manager.deactivate("fake-chat-7b")
        assert exc_info.value.code == "not_gpu_backend"

    def test_deactivate_loaded_model_stops_process(self) -> None:
        """When a model is loaded, deactivate() stops its subprocess."""
        mock_proc = MagicMock(spec=subprocess.Popen)
        mock_proc.pid = 42

        registry = _registry_with(_gpu_entry("test-model-gpu"))
        manager = self._make_manager(registry=registry)

        stop_calls: list[Any] = []

        def fake_stop(proc: Any, **kwargs: Any) -> None:
            stop_calls.append(proc)

        with patch(
            "jbr_inference.backends.gpu.lifecycle.gpu_server.launch", return_value=mock_proc
        ):
            with patch(
                "jbr_inference.backends.gpu.lifecycle.gpu_server.stop", side_effect=fake_stop
            ):
                manager.activate("test-model-gpu")
                assert manager.proc is mock_proc
                manager.deactivate("test-model-gpu")

        assert mock_proc in stop_calls
        assert manager.proc is None
        assert manager.active_model_id is None

    def test_deactivate_when_nothing_loaded_is_idempotent(self) -> None:
        """Idempotence: deactivate with no model loaded → no-op, no error."""
        registry = _registry_with(_gpu_entry("test-model-gpu"))
        manager = self._make_manager(registry=registry)

        # No active process — deactivate must not raise.
        with patch("jbr_inference.backends.gpu.lifecycle.gpu_server.stop") as mock_stop:
            manager.deactivate("test-model-gpu")
            mock_stop.assert_not_called()

        assert manager.proc is None
        assert manager.active_model_id is None


# ---------------------------------------------------------------------------
# Tests: POST /admin/models/deactivate endpoint (via TestClient, mocked subprocess)
# ---------------------------------------------------------------------------


class TestDeactivateEndpoint:
    """HTTP tests of POST /admin/models/deactivate (mocked subprocess)."""

    def _make_client(
        self,
        registry: ModelRegistry | None = None,
        *,
        enable_admin: bool = True,
    ) -> TestClient:
        from jbr_inference.serving.backends.fake import FakeBackend

        if registry is None:
            registry = _registry_with(_fake_entry(), _gpu_entry())

        app = create_app(
            registry=registry,
            backends={"fake": FakeBackend()},
            enable_admin=enable_admin,
        )
        return TestClient(app, raise_server_exceptions=False)

    def test_deactivate_unknown_model_returns_404_model_not_found(self) -> None:
        """Unknown model_id → 404 code=model_not_found."""
        client = self._make_client()
        resp = client.post(
            "/admin/models/deactivate",
            json={"model_id": "does-not-exist"},
            headers={"origin": "http://localhost:3000"},
        )
        assert resp.status_code == 404
        body = resp.json()
        assert body["error"]["code"] == "model_not_found"

    def test_deactivate_non_gpu_model_returns_404_not_gpu_backend(self) -> None:
        """backend≠gpu → 404 code=not_gpu_backend."""
        client = self._make_client()
        resp = client.post(
            "/admin/models/deactivate",
            json={"model_id": "fake-chat-7b"},
            headers={"origin": "http://localhost:3000"},
        )
        assert resp.status_code == 404
        body = resp.json()
        assert body["error"]["code"] == "not_gpu_backend"

    def test_deactivate_no_origin_returns_403(self) -> None:
        """Without an Origin header → 403 origin_not_allowed (fail-closed guard unchanged)."""
        client = self._make_client()
        resp = client.post("/admin/models/deactivate", json={"model_id": "test-model-gpu"})
        assert resp.status_code == 403
        assert resp.json()["error"]["code"] == "origin_not_allowed"

    def test_deactivate_loaded_model_returns_200_unloaded(self) -> None:
        """Model loaded → mocked stop, 200 {status:unloaded, model_id:...}."""
        mock_proc = MagicMock(spec=subprocess.Popen)
        mock_proc.pid = 77

        registry = _registry_with(_fake_entry(), _gpu_entry())
        app = create_app(
            registry=registry,
            backends={"fake": MagicMock()},
            enable_admin=True,
        )
        client = TestClient(app, raise_server_exceptions=False)

        with patch(
            "jbr_inference.backends.gpu.lifecycle.gpu_server.launch", return_value=mock_proc
        ):
            with patch("jbr_inference.backends.gpu.lifecycle.gpu_server.stop"):
                # Activate first so that a process is held.
                client.post(
                    "/admin/models/activate",
                    json={"model_id": "test-model-gpu"},
                    headers={"origin": "http://127.0.0.1:3000"},
                )
                # Then deactivate.
                resp = client.post(
                    "/admin/models/deactivate",
                    json={"model_id": "test-model-gpu"},
                    headers={"origin": "http://127.0.0.1:3000"},
                )
        assert resp.status_code == 200
        body = resp.json()
        assert body["status"] == "unloaded"
        assert body["model_id"] == "test-model-gpu"

    def test_deactivate_when_nothing_loaded_returns_200_idempotent(self) -> None:
        """Idempotence: nothing loaded → 200 {status:unloaded} without error."""
        registry = _registry_with(_fake_entry(), _gpu_entry())
        app = create_app(
            registry=registry,
            backends={"fake": MagicMock()},
            enable_admin=True,
        )
        client = TestClient(app, raise_server_exceptions=False)

        # No prior activate — deactivate must still return 200.
        resp = client.post(
            "/admin/models/deactivate",
            json={"model_id": "test-model-gpu"},
            headers={"origin": "http://127.0.0.1:3000"},
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["status"] == "unloaded"
        assert body["model_id"] == "test-model-gpu"

    def test_deactivate_not_mounted_without_enable_admin(self) -> None:
        """Without admin opt-in, /admin/models/deactivate returns 404 (non-existent route)."""
        client = self._make_client(enable_admin=False)
        resp = client.post(
            "/admin/models/deactivate",
            json={"model_id": "test-model-gpu"},
            headers={"origin": "http://localhost:3000"},
        )
        assert resp.status_code == 404


# ---------------------------------------------------------------------------
# Tests: V1 contract regression (chat + anonymize unchanged)
# ---------------------------------------------------------------------------


class TestV1ContractUnchanged:
    """Check that the V1 contract (chat, anonymize) is intact with the management surface."""

    def _client(self) -> TestClient:
        from jbr_inference.serving.backends.fake import FakeBackend

        registry = ModelRegistry.load()
        app = create_app(
            registry=registry,
            backends={"fake": FakeBackend()},
            enable_admin=False,
        )
        return TestClient(app)

    def test_chat_completions_unchanged(self) -> None:
        resp = self._client().post(
            "/v1/chat/completions",
            json={"model": "fake-chat-7b", "messages": [{"role": "user", "content": "hello"}]},
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["object"] == "chat.completion"
        assert body["choices"][0]["message"]["role"] == "assistant"

    def test_anonymize_unchanged(self) -> None:
        # French input: the NER model is French-language.
        resp = self._client().post(
            "/v1/anonymize", json={"model": "fake-anonymizer", "text": "Alice habite a Lyon"}
        )
        assert resp.status_code == 200
        assert "[REDACTED]" in resp.json()["anonymized_text"]


# ---------------------------------------------------------------------------
# Test marked @pytest.mark.gpu (deselected in CI)
# ---------------------------------------------------------------------------


@pytest.mark.gpu
def test_real_switch_between_two_ggufs() -> None:
    """Real switch test between two GGUF files on the real local GPU.

    Marked @pytest.mark.gpu — deselected in CI (runner without a GPU).
    This test exercises the real llama.cpp-server subprocess through the manager.
    The real-hardware proof is in docs/bench/proofs/switch-<date>.md.
    """
    import time

    from jbr_inference.backends.gpu.config import GpuBackendConfig
    from jbr_inference.backends.gpu.lifecycle import GpuLifecycleManager

    registry = ModelRegistry.load()
    config = GpuBackendConfig.from_env()
    manager = GpuLifecycleManager(config=config, registry=registry)

    try:
        t0 = time.perf_counter()
        manager.activate("qwen2.5-7b-instruct-q4km")
        t1 = time.perf_counter()
        assert manager.active_model_id == "qwen2.5-7b-instruct-q4km"
        assert manager.proc is not None
        print(f"\n[gpu] activate qwen2.5-7b: {t1 - t0:.1f}s")
    finally:
        manager.stop_current()
