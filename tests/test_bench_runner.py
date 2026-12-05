"""Offline tests of the bench harness, against the fake backend (deterministic).

CI never exercises a real backend (GPU/NPU): these tests cover (a) the pure
measurement/aggregation functions (`percentiles`, `approx_token_count`,
`summarize`, `render_markdown`), and (b) the harness run through
`fastapi.testclient.TestClient` against `FakeBackend`: same HTTP protocol
as the real target, zero network, zero GPU/NPU dependency.
"""

from __future__ import annotations

import json
from pathlib import Path

from fastapi.testclient import TestClient

from jbr_inference.bench.runner import (
    AnonymizeSample,
    BenchConfig,
    BenchResult,
    ChatSample,
    RequestCapture,
    approx_token_count,
    percentiles,
    render_markdown,
    run_anonymize_bench,
    run_bench,
    run_chat_bench,
    summarize,
    write_report,
)
from jbr_inference.models.registry import ModelRegistry
from jbr_inference.serving.app import create_app
from jbr_inference.serving.backends.fake import FakeBackend


def _client(*, fake_available: bool = True) -> TestClient:
    registry = ModelRegistry.load()
    app = create_app(registry=registry, backends={"fake": FakeBackend(available=fake_available)})
    return TestClient(app)


# --- percentiles (pure) ---------------------------------------------------------------


def test_percentiles_empty_returns_zero() -> None:
    assert percentiles([]) == (0.0, 0.0)


def test_percentiles_single_value() -> None:
    assert percentiles([0.42]) == (0.42, 0.42)


def test_percentiles_five_values_nearest_rank() -> None:
    # sorted: [0.1, 0.2, 0.3, 0.4, 0.5] -> p50 index round(0.5*4)=2 -> 0.3
    #                                  -> p95 index round(0.95*4)=4 -> 0.5
    latencies = [0.5, 0.1, 0.3, 0.2, 0.4]
    assert percentiles(latencies) == (0.3, 0.5)


# --- approx_token_count (pure, never a real tokenizer) -------------------------------


def test_approx_token_count_empty_string_floors_to_one() -> None:
    assert approx_token_count("") == 1


def test_approx_token_count_scales_with_length() -> None:
    assert approx_token_count("abcd") == 1  # 4 chars / 4
    assert approx_token_count("abcdefgh") == 2  # 8 chars / 4


# --- run_chat_bench / run_anonymize_bench against the fake (TestClient) --------------


def test_run_chat_bench_quality_pass_when_expected_substring_present() -> None:
    client = _client()
    samples = (ChatSample(prompt="Hello Paris", expected_substrings=("paris",)),)
    result = run_chat_bench(client, target="fake", model_id="fake-chat-7b", samples=samples)
    assert result.status == "ok"
    assert result.n_requests == 1
    assert result.n_errors == 0
    assert result.quality_total == 1
    assert result.quality_passed == 1
    assert result.captures[0].ok is True
    assert result.captures[0].response is not None
    assert "paris" in result.captures[0].response["choices"][0]["message"]["content"].lower()


def test_run_chat_bench_quality_fail_when_expected_substring_absent() -> None:
    client = _client()
    samples = (ChatSample(prompt="Hello", expected_substrings=("motquinexistepas",)),)
    result = run_chat_bench(client, target="fake", model_id="fake-chat-7b", samples=samples)
    assert result.status == "ok"
    assert result.quality_total == 1
    assert result.quality_passed == 0


def test_run_chat_bench_captures_latency_positive() -> None:
    client = _client()
    result = run_chat_bench(client, target="fake", model_id="fake-chat-7b")
    assert result.n_requests == len(result.captures)
    assert all(c.latency_s >= 0.0 for c in result.captures)


def test_run_anonymize_bench_quality_pass_on_known_entities() -> None:
    client = _client()
    samples = (  # recorded French sample: the NER model is French-language
        AnonymizeSample(text="Jean vit a Paris", expected_entity_substrings=("Jean", "Paris")),
    )
    result = run_anonymize_bench(client, target="fake", model_id="fake-anonymizer", samples=samples)
    assert result.status == "ok"
    assert result.quality_passed == 1
    assert result.quality_total == 1


def test_run_anonymize_bench_quality_fail_when_entity_missing() -> None:
    client = _client()
    samples = (  # recorded French sample: the NER model is French-language
        AnonymizeSample(text="Jean vit a Paris", expected_entity_substrings=("EntiteAbsente",)),
    )
    result = run_anonymize_bench(client, target="fake", model_id="fake-anonymizer", samples=samples)
    assert result.quality_passed == 0
    assert result.quality_total == 1


# --- Clean degradation (unavailable backend) ------------------------------------------


def test_run_chat_bench_degrades_on_unavailable_backend_without_crashing() -> None:
    client = _client(fake_available=False)
    result = run_chat_bench(client, target="fake", model_id="fake-chat-7b")
    assert result.status == "unavailable"
    assert result.n_errors == result.n_requests
    assert all(c.error == "backend_unavailable" for c in result.captures)
    # no exception raised up to here = the proof of the clean degradation


def test_run_anonymize_bench_degrades_on_unavailable_backend_without_crashing() -> None:
    client = _client(fake_available=False)
    result = run_anonymize_bench(client, target="fake", model_id="fake-anonymizer")
    assert result.status == "unavailable"
    assert result.n_errors == result.n_requests


# --- run_bench (orchestration, independent targets) ------------------------------------


def test_run_bench_wires_fake_target_chat_and_anonymize() -> None:
    client = _client()
    config = BenchConfig(targets=("fake",))
    results = run_bench(client, config)
    assert {r.task for r in results} == {"chat", "anonymize"}
    assert all(r.target == "fake" for r in results)
    assert all(r.status == "ok" for r in results)


def test_run_bench_empty_targets_returns_empty_list() -> None:
    client = _client()
    config = BenchConfig(targets=())
    assert run_bench(client, config) == []


# --- summarize (pure aggregation) -------------------------------------------------------


def test_summarize_chat_computes_approx_throughput() -> None:
    result = BenchResult(target="fake", model_id="fake-chat-7b", task="chat", status="ok")
    result.captures.append(
        RequestCapture(
            request={"model": "fake-chat-7b"},
            response={"choices": [{"message": {"content": "abcdefgh"}}]},  # 8 chars -> 2 tokens
            latency_s=2.0,
            ok=True,
            quality_passed=True,
        )
    )
    summary = summarize(result)
    assert summary["n_requests"] == 1
    assert summary["latency_p50_s"] == 2.0
    assert summary["throughput_tokens_per_s_approx"] == 1.0  # 2 tokens / 2.0 s


def test_summarize_anonymize_computes_requests_per_s() -> None:
    result = BenchResult(target="fake", model_id="fake-anonymizer", task="anonymize", status="ok")
    for _ in range(2):
        result.captures.append(
            RequestCapture(
                request={"model": "fake-anonymizer"},
                response={"entities": [], "anonymized_text": ""},
                latency_s=0.5,
                ok=True,
                quality_passed=True,
            )
        )
    summary = summarize(result)
    assert summary["n_requests"] == 2
    assert summary["throughput_requests_per_s"] == 2.0  # 2 requests / 1.0 s total


def test_summarize_unavailable_target_has_zero_quality_total() -> None:
    result = BenchResult(
        target="npu",
        model_id="ner-anonymizer-fr-int8",
        task="anonymize",
        status="unavailable",
    )
    result.captures.append(
        RequestCapture(
            request={"model": "ner-anonymizer-fr-int8"},
            response={"error": {"code": "backend_unavailable"}},
            latency_s=0.01,
            ok=False,
            quality_passed=None,
            error="backend_unavailable",
        )
    )
    summary = summarize(result)
    assert summary["status"] == "unavailable"
    assert summary["quality_total"] == 0
    # no "ok" latency -> no division by zero
    assert summary["throughput_requests_per_s"] == 0.0


# --- render_markdown + write_report (committable report) --------------------------------


def test_render_markdown_contains_methodology_and_table() -> None:
    client = _client()
    results = run_bench(client, BenchConfig(targets=("fake",)))
    report = render_markdown(results, generated_at="2026-01-01T00:00:00+00:00")
    assert "Methodology" in report
    assert "honest" in report or "Honesty" in report
    assert "fake" in report
    assert "Captured raw outputs" in report


def test_write_report_writes_valid_json_and_markdown(tmp_path: Path) -> None:
    client = _client()
    results = run_bench(client, BenchConfig(targets=("fake",)))
    json_path, md_path = write_report(results, out_dir=tmp_path, date="2026-01-01")
    assert json_path == tmp_path / "2026-01-01.json"
    assert md_path == tmp_path / "2026-01-01.md"
    assert json_path.exists()
    assert md_path.exists()

    payload = json.loads(json_path.read_text())
    assert "generated_at_utc" in payload
    assert len(payload["results"]) == 2
    for entry in payload["results"]:
        assert "captures" in entry
        assert entry["captures"]  # at least one raw capture, not an empty summary

    assert "Bench NPU vs GPU" in md_path.read_text()
