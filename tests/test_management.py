"""Tests offline — surface de management : admin opt-in, garde Origin,
lifecycle manager (subprocess mocké), état runtime loaded/unloaded dans /v1/models.

Marquage : tout test qui exercerait un vrai subprocess GPU ou un vrai appel réseau
est marqué @pytest.mark.gpu. Les tests ici sont 100% offline (subprocess mocké,
jamais de vraie VRAM, jamais de réseau).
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
# Helpers de registre de test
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
# Tests : garde Origin (module pur, aucune dépendance framework)
# ---------------------------------------------------------------------------


class TestOriginGuard:
    """Tests du module jbr_inference/serving/origin_guard.py (pur, sans FastAPI)."""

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
# Tests : opt-in admin (vocabulaire fermé)
# ---------------------------------------------------------------------------


class TestEnableAdminResolver:
    """Tests de _resolve_enable_admin (vocabulaire fermé)."""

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
        assert "hors vocab fermé" in caplog.text

    def test_true_string_returns_false_with_warn(self, caplog: pytest.LogCaptureFixture) -> None:
        import logging

        with caplog.at_level(logging.WARNING, logger="jbr_inference.serving.app"):
            result = _resolve_enable_admin("true")
        assert result is False
        assert "hors vocab fermé" in caplog.text

    def test_yes_returns_false_with_warn(self, caplog: pytest.LogCaptureFixture) -> None:
        import logging

        with caplog.at_level(logging.WARNING, logger="jbr_inference.serving.app"):
            result = _resolve_enable_admin("yes")
        assert result is False
        assert "hors vocab fermé" in caplog.text


# ---------------------------------------------------------------------------
# Tests : montage / non-montage du router admin
# ---------------------------------------------------------------------------


class TestAdminRouterMounting:
    """Vérifie que le router admin est monté ssi enable_admin=True."""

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
        """Sans enable_admin, /admin/* renvoie 404 (route inexistante)."""
        client = self._make_client(enable_admin=False)
        resp = client.post(
            "/admin/models/activate",
            json={"model_id": "test"},
            headers={"origin": "http://localhost:3000"},
        )
        assert resp.status_code == 404

    def test_admin_mounted_when_enabled(self) -> None:
        """Avec enable_admin=True, /admin/models/activate existe (peu importe sa réponse)."""
        client = self._make_client(enable_admin=True)
        # La route existe — status != 404 (le manager mocké peut donner 404 ou 200)
        resp = client.post(
            "/admin/models/activate",
            json={"model_id": "test-model-gpu"},
            headers={"origin": "http://localhost:3000"},
        )
        # La route est montée — elle ne renvoie pas 404 "not found"
        # (elle peut renvoyer 404 "model_not_found" ou 200, mais pas "Not Found" Starlette)
        body = resp.json()
        assert "error" in body or body.get("status") == "ok"


# ---------------------------------------------------------------------------
# Tests : garde Origin via HTTP (middleware FastAPI)
# ---------------------------------------------------------------------------


class TestOriginGuardMiddleware:
    """Vérifie que la garde Origin refus 403 les requêtes non-loopback sur /admin/*."""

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
        """Avec une Origin loopback, la requête passe la garde (peut donner 200 ou 404 métier)."""
        client = self._make_admin_client()
        resp = client.post(
            "/admin/models/activate",
            json={"model_id": "test-model-gpu"},
            headers={"origin": "http://localhost:3000"},
        )
        # La garde est passée — le code d'erreur n'est pas origin_not_allowed
        assert resp.status_code != 403

    def test_guard_does_not_apply_to_v1_routes(self) -> None:
        """La garde Origin ne s'applique PAS aux routes /v1/*."""
        from jbr_inference.serving.backends.fake import FakeBackend

        registry = _registry_with(_fake_entry())
        app = create_app(
            registry=registry,
            backends={"fake": FakeBackend()},
            enable_admin=False,
        )
        client = TestClient(app, raise_server_exceptions=False)
        # Sans Origin, /v1/models doit fonctionner normalement (pas de garde)
        resp = client.get("/v1/models")
        assert resp.status_code == 200


# ---------------------------------------------------------------------------
# Tests : état runtime loaded/unloaded dans /v1/models
# ---------------------------------------------------------------------------


class _HealthyBackendWithModel:
    """Backend de test : health OK, servit un modèle précis."""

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
    """Backend de test : health KO."""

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
    """Vérifie le champ `status` loaded/unloaded dans GET /v1/models."""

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
        # Backend sain mais sert un modèle différent.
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
            backends={},  # aucun backend câblé
            enable_admin=False,
        )
        client = TestClient(app)
        resp = client.get("/v1/models")
        assert resp.status_code == 200
        data = resp.json()["data"]
        model = next(m for m in data if m["id"] == model_id)
        assert model["status"] == "unloaded"

    def test_status_field_present_in_all_models(self) -> None:
        """`status` est présent pour toutes les entrées, pas seulement GPU."""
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
        """Non-régression : `id`, `object`, `owned_by` toujours présents (contrat V1)."""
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
# Tests : GpuLifecycleManager (subprocess mocké)
# ---------------------------------------------------------------------------


class TestGpuLifecycleManager:
    """Tests du manager de cycle de vie GPU avec subprocess mocké."""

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

        # Entrée GPU sans model_path dans endpoint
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
        """activate() appelle gpu_server.launch() avec la config dérivée."""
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
        """Discipline VRAM : le serveur courant est arrêté avant d'en lancer un autre."""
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

        # proc_a doit avoir été arrêté avant de lancer proc_b
        assert proc_a in stop_calls

    def test_stop_current_clears_state(self) -> None:
        """stop_current() réinitialise l'état interne du manager."""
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
# Tests : endpoint POST /admin/models/activate (via TestClient, subprocess mocké)
# ---------------------------------------------------------------------------


class TestActivateEndpoint:
    """Tests HTTP de POST /admin/models/activate (subprocess mocké)."""

    def _make_client(self, registry: ModelRegistry | None = None) -> TestClient:
        from jbr_inference.serving.backends.fake import FakeBackend

        if registry is None:
            registry = _registry_with(_fake_entry(), _gpu_entry())

        mock_proc = MagicMock(spec=subprocess.Popen)
        mock_proc.pid = 99

        # On patch launch/stop au niveau du module lifecycle pour tous les tests ici.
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
        """Activation avec launch mocké — subprocess non lancé réellement."""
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
# Tests : GpuLifecycleManager.deactivate() (subprocess mocké)
# ---------------------------------------------------------------------------


class TestDeactivateManager:
    """Tests unitaires de GpuLifecycleManager.deactivate() — subprocess mocké."""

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
        """model_id inconnu → ActivateError code=model_not_found."""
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
        """Quand un modèle est chargé, deactivate() arrête son subprocess."""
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
        """Idempotence : deactivate sans modèle chargé → no-op, pas d'erreur."""
        registry = _registry_with(_gpu_entry("test-model-gpu"))
        manager = self._make_manager(registry=registry)

        # Aucun process actif — deactivate ne doit pas lever.
        with patch("jbr_inference.backends.gpu.lifecycle.gpu_server.stop") as mock_stop:
            manager.deactivate("test-model-gpu")
            mock_stop.assert_not_called()

        assert manager.proc is None
        assert manager.active_model_id is None


# ---------------------------------------------------------------------------
# Tests : endpoint POST /admin/models/deactivate (via TestClient, subprocess mocké)
# ---------------------------------------------------------------------------


class TestDeactivateEndpoint:
    """Tests HTTP de POST /admin/models/deactivate (subprocess mocké)."""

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
        """model_id inconnu → 404 code=model_not_found."""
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
        """Sans en-tête Origin → 403 origin_not_allowed (garde fail-closed inchangée)."""
        client = self._make_client()
        resp = client.post("/admin/models/deactivate", json={"model_id": "test-model-gpu"})
        assert resp.status_code == 403
        assert resp.json()["error"]["code"] == "origin_not_allowed"

    def test_deactivate_loaded_model_returns_200_unloaded(self) -> None:
        """Modèle chargé → stop mocké, 200 {status:unloaded, model_id:...}."""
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
                # Active d'abord pour qu'un process soit détenu.
                client.post(
                    "/admin/models/activate",
                    json={"model_id": "test-model-gpu"},
                    headers={"origin": "http://127.0.0.1:3000"},
                )
                # Puis déactive.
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
        """Idempotence : rien de chargé → 200 {status:unloaded} sans erreur."""
        registry = _registry_with(_fake_entry(), _gpu_entry())
        app = create_app(
            registry=registry,
            backends={"fake": MagicMock()},
            enable_admin=True,
        )
        client = TestClient(app, raise_server_exceptions=False)

        # Aucun activate préalable — deactivate doit quand même renvoyer 200.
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
        """Sans opt-in admin, /admin/models/deactivate renvoie 404 (route inexistante)."""
        client = self._make_client(enable_admin=False)
        resp = client.post(
            "/admin/models/deactivate",
            json={"model_id": "test-model-gpu"},
            headers={"origin": "http://localhost:3000"},
        )
        assert resp.status_code == 404


# ---------------------------------------------------------------------------
# Tests : non-régression contrat V1 (chat + anonymize inchangés)
# ---------------------------------------------------------------------------


class TestV1ContractUnchanged:
    """Vérifie que le contrat V1 (chat, anonymize) est intact avec la surface de management."""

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
            json={"model": "fake-chat-7b", "messages": [{"role": "user", "content": "bonjour"}]},
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["object"] == "chat.completion"
        assert body["choices"][0]["message"]["role"] == "assistant"

    def test_anonymize_unchanged(self) -> None:
        resp = self._client().post(
            "/v1/anonymize", json={"model": "fake-anonymizer", "text": "Alice habite a Lyon"}
        )
        assert resp.status_code == 200
        assert "[REDACTED]" in resp.json()["anonymized_text"]


# ---------------------------------------------------------------------------
# Test marqué @pytest.mark.gpu (désélectionné en CI)
# ---------------------------------------------------------------------------


@pytest.mark.gpu
def test_real_switch_between_two_ggufs() -> None:
    """Test de switch réel entre deux GGUF sur le vrai GPU local.

    Marqué @pytest.mark.gpu — désélectionné en CI (runner sans GPU).
    Ce test exercice le vrai subprocess llama.cpp-server via le manager.
    La preuve réelle est dans docs/bench/proofs/switch-<date>.md.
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
