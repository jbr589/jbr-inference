"""SSE streaming tests — offline, deterministic fake backend.

Covers:
1. Complete SSE stream (sequential chunks + [DONE]) via the fake backend.
2. Non-stream contract (stream:false / absent) **strictly unchanged** (V1 non-regression).
3. Mid-stream error (BackendUnavailableError after the 1st chunk) -> clean SSE error event.
4. Start-up error (backend unavailable before the 1st chunk) -> clean SSE error event.
5. Usage (stays at 0 in V1) — non-regression of the blocking path.

Command: `uv run pytest tests/test_streaming.py -q -m "not gpu and not npu"`.
"""

from __future__ import annotations

import json

from fastapi.testclient import TestClient

from jbr_inference.models.registry import ModelRegistry
from jbr_inference.serving.app import create_app
from jbr_inference.serving.backends.fake import FakeBackend

_MODEL = "fake-chat-7b"
_MESSAGES_HELLO = [{"role": "user", "content": "hello"}]


def _client(*, available: bool = True, fail_mid_stream: bool = False) -> TestClient:
    registry = ModelRegistry.load()
    fake = FakeBackend(available=available, fail_mid_stream=fail_mid_stream)
    app = create_app(registry=registry, backends={"fake": fake})
    # `raise_server_exceptions=False`: we want the HTTP response, not for TestClient
    # to re-raise internal exceptions.
    return TestClient(app, raise_server_exceptions=False)


def _collect_sse_lines(client: TestClient, messages: list[dict], **extra: object) -> list[str]:
    """Collect the non-empty lines of an SSE stream via a stream:true request."""
    payload = {"model": _MODEL, "messages": messages, "stream": True, **extra}
    lines: list[str] = []
    with client.stream("POST", "/v1/chat/completions", json=payload) as resp:
        assert resp.status_code == 200
        for raw in resp.iter_lines():
            stripped = raw.strip()
            if stripped:
                lines.append(stripped)
    return lines


def _parse_chunks(lines: list[str]) -> list[dict]:
    """Parse the `data: <JSON>` lines (except `data: [DONE]`) into dicts."""
    chunks = []
    for line in lines:
        if not line.startswith("data: "):
            continue
        data_str = line[len("data: ") :]
        if data_str == "[DONE]":
            continue
        chunks.append(json.loads(data_str))
    return chunks


# ---------------------------------------------------------------------------
# 1. Complete SSE stream
# ---------------------------------------------------------------------------


def test_stream_true_returns_text_event_stream() -> None:
    """The response carries `Content-Type: text/event-stream`."""
    client = _client()
    payload = {"model": _MODEL, "messages": _MESSAGES_HELLO, "stream": True}
    with client.stream("POST", "/v1/chat/completions", json=payload) as resp:
        assert resp.status_code == 200
        assert "text/event-stream" in resp.headers["content-type"]


def test_stream_yields_data_lines_and_done() -> None:
    """The stream contains at least one content chunk and ends with `data: [DONE]`."""
    client = _client()
    lines = _collect_sse_lines(client, _MESSAGES_HELLO)

    assert lines, "The stream must contain at least one line"
    last = lines[-1]
    assert last == "data: [DONE]", f"Expected last line 'data: [DONE]', got: {last!r}"

    # At least one content chunk (besides the opening chunk and the final chunk).
    content_lines = [ln for ln in lines if ln.startswith("data: ") and ln != "data: [DONE]"]
    assert len(content_lines) >= 2, "Expected at least 2 data chunks (opening + content)"


def test_stream_chunks_are_valid_chat_completion_chunk() -> None:
    """Every `data:` line (except [DONE]) is a valid `chat.completion.chunk` JSON."""
    client = _client()
    messages = [{"role": "user", "content": "hi"}]
    lines = _collect_sse_lines(client, messages)
    chunks = _parse_chunks(lines)

    assert chunks, "No JSON chunk found"
    for chunk in chunks:
        obj = chunk["object"]
        assert obj == "chat.completion.chunk", f"unexpected object: {obj!r}"
        assert chunk["model"] == _MODEL
        assert "choices" in chunk
        assert len(chunk["choices"]) == 1
        assert "delta" in chunk["choices"][0]

    # First chunk: role=assistant, content=""
    first = chunks[0]
    assert first["choices"][0]["delta"].get("role") == "assistant"

    # Aggregated content: must match the fake response.
    aggregated = "".join(c["choices"][0]["delta"].get("content") or "" for c in chunks)
    assert "hi" in aggregated or "[fake:" in aggregated


def test_stream_reconstructs_full_response() -> None:
    """The aggregated chunks reconstitute the complete fake response."""
    prompt = "reconstruct me"
    client = _client()
    expected = f"[fake:{_MODEL}] echo: {prompt}"

    messages = [{"role": "user", "content": prompt}]
    lines = _collect_sse_lines(client, messages)
    chunks = _parse_chunks(lines)

    content_parts = [c["choices"][0]["delta"].get("content") or "" for c in chunks]
    assert "".join(content_parts) == expected


# ---------------------------------------------------------------------------
# 2. V1 non-regression (stream:false / absent)
# ---------------------------------------------------------------------------


def test_stream_false_returns_blocking_response() -> None:
    """stream:false -> V1 blocking JSON response, unchanged."""
    client = _client()
    payload = {
        "model": _MODEL,
        "messages": [{"role": "user", "content": "hello"}],
        "stream": False,
    }
    resp = client.post("/v1/chat/completions", json=payload)
    assert resp.status_code == 200
    body = resp.json()
    assert body["object"] == "chat.completion"
    assert body["choices"][0]["message"]["role"] == "assistant"
    assert "hello" in body["choices"][0]["message"]["content"]


def test_stream_absent_returns_blocking_response() -> None:
    """stream absent -> V1 blocking JSON response, unchanged."""
    client = _client()
    resp = client.post(
        "/v1/chat/completions",
        json={"model": _MODEL, "messages": [{"role": "user", "content": "hi"}]},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["object"] == "chat.completion"
    assert body["usage"]["prompt_tokens"] == 0  # Usage always 0 in V1.


def test_stream_false_usage_zero_unchanged() -> None:
    """Non-regression: usage stays at zero in V1 (outside the scope of streaming)."""
    client = _client()
    payload = {
        "model": _MODEL,
        "messages": [{"role": "user", "content": "hi"}],
        "stream": False,
    }
    resp = client.post("/v1/chat/completions", json=payload)
    assert resp.status_code == 200
    usage = resp.json()["usage"]
    assert usage == {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}


# ---------------------------------------------------------------------------
# 3. Mid-stream error
# ---------------------------------------------------------------------------


def test_stream_mid_stream_error_emits_sse_error_event() -> None:
    """Mid-stream network failure -> JSON error SSE event (no [DONE], clean stream)."""
    client = _client(fail_mid_stream=True)
    messages = [{"role": "user", "content": "test"}]
    payload = {"model": _MODEL, "messages": messages, "stream": True}
    lines: list[str] = []
    with client.stream("POST", "/v1/chat/completions", json=payload) as resp:
        assert resp.status_code == 200  # Stream already started -> still 200.
        for raw in resp.iter_lines():
            stripped = raw.strip()
            if stripped:
                lines.append(stripped)

    # Must NOT end with [DONE] (failure -> no normal termination).
    assert lines[-1] != "data: [DONE]", "A mid-stream error must not emit [DONE]"

    # Must contain at least one content SSE event (before the failure).
    content_lines = [ln for ln in lines if ln.startswith("data: ") and ln != "data: [DONE]"]
    assert content_lines, "Expected at least one chunk before the failure"

    # The last event must be an error JSON.
    last_data = lines[-1][len("data: ") :]
    err = json.loads(last_data)
    assert "error" in err, f"Expected an error event, got: {last_data!r}"
    assert err["error"]["code"] == "backend_unavailable"
    assert err["error"]["type"] == "service_unavailable_error"


# ---------------------------------------------------------------------------
# 4. Start-up error (backend unavailable before the 1st chunk)
# ---------------------------------------------------------------------------


def test_stream_backend_unavailable_returns_503() -> None:
    """Backend unavailable -> 503 JSON (detected in _resolve before the stream starts)."""
    client = _client(available=False)
    payload = {
        "model": _MODEL,
        "messages": [{"role": "user", "content": "hi"}],
        "stream": True,
    }
    # We use client.post (non-stream) to read the JSON body of the 503.
    # validate_chat_stream() raises ServingError BEFORE the StreamingResponse is created,
    # so FastAPI returns a real 503 JSON (not an SSE stream).
    resp = client.post("/v1/chat/completions", json=payload)
    assert resp.status_code == 503
    body = resp.json()
    assert body["error"]["code"] == "backend_unavailable"


# ---------------------------------------------------------------------------
# 5. Non-stream content type unchanged
# ---------------------------------------------------------------------------


def test_non_stream_content_type_is_json() -> None:
    """Non-stream -> Content-Type application/json (V1 unchanged)."""
    client = _client()
    resp = client.post(
        "/v1/chat/completions",
        json={"model": _MODEL, "messages": [{"role": "user", "content": "test"}]},
    )
    assert resp.status_code == 200
    assert "application/json" in resp.headers["content-type"]
