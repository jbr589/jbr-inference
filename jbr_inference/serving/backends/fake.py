"""Fake backend — in-memory implementation of the `Backend` protocol.

Active by default in tests and CI: no network, no real computation, **deterministic**
(never random) responses so that the contract tests stay
stable. This is what makes the common contract testable offline — CI
never calls a real backend (GPU/NPU).

Streaming — `generate_stream`: yields content chunks word by word, a
deterministic stream (tokens = words of the fake response) so that offline tests
check: chunk sequence + termination + mid-stream error.
"""

import re
from collections.abc import Iterator
from typing import Any

from jbr_inference.serving.backends.base import BackendUnavailableError

# Toy heuristic for the dummy anonymisation: any word starting with a
# capital letter (sentence start not distinguished here — this is a FAKE, not
# a real NER) is treated as an entity to redact. Enough to exercise the
# contract (entities + span + anonymised text) without depending on a real model.
_FAKE_ENTITY_PATTERN = re.compile(r"\b[A-Z][a-zA-Z]+\b")


class FakeBackend:
    """Deterministic in-memory backend (implements the `Backend` protocol).

    `set_available(False)` simulates unavailability — used by the router/API
    tests to exercise controlled degradation (503, never a bare 500).

    `fail_mid_stream=True`: health() OK, generate_stream() starts then raises
    `BackendUnavailableError` after the first chunk — simulates a mid-stream
    network failure for the mid-stream error tests.
    """

    name = "fake"

    def __init__(self, *, available: bool = True, fail_mid_stream: bool = False) -> None:
        self._available = available
        self._fail_mid_stream = fail_mid_stream

    def set_available(self, available: bool) -> None:
        """Toggle the simulated availability (degradation tests)."""
        self._available = available

    def health(self) -> bool:
        return self._available

    def available_models(self) -> list[str]:
        return ["fake-chat-7b", "fake-anonymizer"]

    def generate(
        self, *, model: str, messages: list[dict[str, str]], **params: Any
    ) -> dict[str, Any]:
        if not self._available:
            raise BackendUnavailableError(f"fake backend unavailable (model={model!r})")
        last_user_content = next(
            (m["content"] for m in reversed(messages) if m.get("role") == "user"), ""
        )
        return {"role": "assistant", "content": f"[fake:{model}] echo: {last_user_content}"}

    def generate_stream(
        self, *, model: str, messages: list[dict[str, str]], **params: Any
    ) -> Iterator[str]:
        """Deterministic word-by-word stream of the fake response.

        Yields raw content chunks (str). If `fail_mid_stream=True`,
        raises `BackendUnavailableError` after the first chunk — simulates a
        mid-stream network failure for the tests.
        """
        if not self._available:
            raise BackendUnavailableError(f"fake backend unavailable (model={model!r})")
        last_user_content = next(
            (m["content"] for m in reversed(messages) if m.get("role") == "user"), ""
        )
        full_response = f"[fake:{model}] echo: {last_user_content}"
        # Split word by word to produce several chunks (deterministic stream).
        words = full_response.split(" ")
        for i, word in enumerate(words):
            chunk = word if i == 0 else f" {word}"
            yield chunk
            if self._fail_mid_stream and i == 0:
                raise BackendUnavailableError(f"fake mid-stream failure (model={model!r})")

    def run(self, *, model: str, task: str, payload: dict[str, Any]) -> dict[str, Any]:
        if not self._available:
            raise BackendUnavailableError(f"fake backend unavailable (model={model!r})")
        if task != "anonymize":
            raise ValueError(f"FakeBackend does not support task {task!r}")
        text = payload.get("text", "")
        entities = [
            {"text": m.group(), "label": "FAKE_PII", "start": m.start(), "end": m.end()}
            for m in _FAKE_ENTITY_PATTERN.finditer(text)
        ]
        anonymized_text = _FAKE_ENTITY_PATTERN.sub("[REDACTED]", text)
        return {"entities": entities, "anonymized_text": anonymized_text}
