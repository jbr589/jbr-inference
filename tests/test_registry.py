"""Tests for the model->backend registry: loading, closed vocabulary with WARN and discard."""

import logging
from pathlib import Path

import pytest

from jbr_inference.models.registry import ModelRegistry

FIXTURES = Path(__file__).parent / "fixtures"


def test_load_default_registry_only_valid_entries() -> None:
    registry = ModelRegistry.load()
    entries = registry.list()
    assert entries, "the default registry must contain at least one entry"
    assert all(entry.backend in {"gpu", "npu", "fake"} for entry in entries)
    assert all(entry.task in {"chat", "anonymize"} for entry in entries)


def test_get_known_model_returns_entry() -> None:
    registry = ModelRegistry.load()
    entry = registry.get("fake-chat-7b")
    assert entry is not None
    assert entry.backend == "fake"
    assert entry.task == "chat"


def test_get_unknown_model_returns_none() -> None:
    registry = ModelRegistry.load()
    assert registry.get("does-not-exist") is None


def test_invalid_backend_entry_is_warned_and_discarded(
    caplog: pytest.LogCaptureFixture,
) -> None:
    with caplog.at_level(logging.WARNING):
        registry = ModelRegistry.load(FIXTURES / "registry_with_invalid_entry.toml")
    assert registry.get("bogus-model") is None
    assert "bogus-model" in caplog.text
    assert "quantum" in caplog.text


def test_invalid_task_entry_is_warned_and_discarded(
    caplog: pytest.LogCaptureFixture,
) -> None:
    with caplog.at_level(logging.WARNING):
        registry = ModelRegistry.load(FIXTURES / "registry_with_invalid_entry.toml")
    assert registry.get("bad-task-model") is None
    assert "bad-task-model" in caplog.text
    assert "translate" in caplog.text


def test_valid_entry_survives_alongside_invalid_ones() -> None:
    registry = ModelRegistry.load(FIXTURES / "registry_with_invalid_entry.toml")
    entry = registry.get("fake-chat-7b")
    assert entry is not None
    assert len(registry.list()) == 1, "only the valid entry must survive loading"
