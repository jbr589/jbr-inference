"""Common bench harness (latency/throughput/quality).

Calls the **common API** (`jbr_inference/serving/app.py`), never the backend services
directly: this is the proof that the `registry -> router ->
adapter` routing works for both backends within the same serving process
(see `jbr_inference/bench/README.md` for the full launch procedure).

**Common** methodology in its shape (p50/p95 latency, throughput, quality
check, capture of the raw outputs), **not** through an identical workload:
the GPU serves a generative LLM (`chat`), the NPU serves a NER encoder
(`anonymize`), so the throughputs are not comparable one-to-one (tokens/s
vs requests/s). Explicit honesty documented in the report rendered by
`render_markdown`, not only in this docstring.

All the measurement/aggregation functions (`percentiles`, `approx_token_count`,
`summarize`, `render_markdown`) are **pure** and testable offline against
the fake backend (`tests/test_bench_runner.py`, `not gpu and not npu`). Only
`main()` (CLI) does real network I/O and writes to disk.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Protocol

import httpx

# --- The subset of httpx.Client/TestClient used here --------------------------------


class HttpClient(Protocol):
    """API subset shared by `httpx.Client` (real target, CLI) and
    `fastapi.testclient.TestClient` (in-memory ASGI app, offline tests); the
    harness never depends concretely on either, only on `.post`."""

    def post(self, url: str, **kwargs: Any) -> Any: ...


# --- FICTITIOUS bench data (never real data) ---------------------------------------


@dataclass(frozen=True)
class ChatSample:
    """A fictitious prompt with a known answer: LLM quality check."""

    prompt: str
    #: at least one of these substrings must appear (case-insensitive)
    #: in the response for the sample to be considered "quality: PASS".
    expected_substrings: tuple[str, ...]


@dataclass(frozen=True)
class AnonymizeSample:
    """A fictitious text with known entities: encoder quality check.

    The label vocabulary differs between the real backend (IO scheme
    `I-PER`/`I-LOC`/`I-ORG`/`I-MISC`) and the heuristic fake (`FAKE_PII`),
    so the check is on the **text** of the detected entities
    (`entities[].text`), never on a specific label.
    """

    text: str
    expected_entity_substrings: tuple[str, ...]


#: Recorded French samples, matched to the committed results (kept verbatim).
#: Fictitious prompts with a publicly known, generic answer, never real data.
#: Deliberately short structure ("answer only with...") to limit the LLM's
#: rambling and make the quality check reliable.
DEFAULT_CHAT_SAMPLES: tuple[ChatSample, ...] = (
    ChatSample(
        prompt="Quelle est la capitale de l'Italie ? Réponds uniquement par le nom de la ville.",
        expected_substrings=("rome",),
    ),
    ChatSample(
        prompt="Combien font neuf plus trois ? Réponds uniquement par le chiffre.",
        expected_substrings=("12",),
    ),
    ChatSample(
        prompt="Quel est l'oppose du mot chaud ? Réponds en un seul mot.",
        expected_substrings=("froid",),
    ),
)

#: Recorded French samples, matched to the committed results (the NER model is
#: French-language). Fictitious texts (invented names/companies/cities) with known
#: entities, close to `docs/bench/proofs/npu-2026-07-21.md` (already verified as
#: detected by the real model), different people/places so as to stay fresh data.
DEFAULT_ANONYMIZE_SAMPLES: tuple[AnonymizeSample, ...] = (
    AnonymizeSample(
        text="Le service client de Claire Petit chez Dupont Informatique se trouve a Nantes.",
        expected_entity_substrings=("Claire Petit", "Nantes"),
    ),
    AnonymizeSample(
        text="Bonjour, je m'appelle Marc Lefevre, j'habite a Toulouse et je travaille "
        "chez Solutions Ouest depuis 2019.",
        expected_entity_substrings=("Marc Lefevre", "Toulouse"),
    ),
    AnonymizeSample(
        text="Contactez Julie Moreau a Strasbourg pour plus d'informations.",
        expected_entity_substrings=("Julie Moreau", "Strasbourg"),
    ),
)


# --- Capture + result ---------------------------------------------------------------


@dataclass
class RequestCapture:
    """Raw output of ONE request: the proof, never an after-the-fact summary."""

    request: dict[str, Any]
    response: dict[str, Any] | None
    latency_s: float
    ok: bool
    #: `None` = no applicable quality check (failed request).
    quality_passed: bool | None
    error: str | None = None


@dataclass
class BenchResult:
    """All the captures of a target/task, + derived metrics (never
    stored twice: computed on demand from `captures`)."""

    target: str  # "gpu" | "npu" | "fake"
    model_id: str
    task: str  # "chat" | "anonymize"
    #: "ok" as long as no request has answered 503 backend_unavailable;
    #: "unavailable" from the first degradation detected (never a crash).
    status: str
    captures: list[RequestCapture] = field(default_factory=list)

    @property
    def latencies_s(self) -> list[float]:
        return [c.latency_s for c in self.captures if c.ok]

    @property
    def n_requests(self) -> int:
        return len(self.captures)

    @property
    def n_errors(self) -> int:
        return sum(1 for c in self.captures if not c.ok)

    @property
    def quality_passed(self) -> int:
        return sum(1 for c in self.captures if c.quality_passed)

    @property
    def quality_total(self) -> int:
        return sum(1 for c in self.captures if c.quality_passed is not None)


# --- Pure measurements (percentiles, throughput) ------------------------------------


def percentiles(latencies_s: list[float]) -> tuple[float, float]:
    """p50/p95 by sorting + "nearest-rank" (no interpolation): pure, deterministic,
    testable offline. `(0.0, 0.0)` if empty: clean degradation, never an
    exception (e.g. target entirely unavailable, zero successful requests)."""
    if not latencies_s:
        return (0.0, 0.0)
    ordered = sorted(latencies_s)
    return (_percentile(ordered, 0.50), _percentile(ordered, 0.95))


def _percentile(ordered: list[float], p: float) -> float:
    if len(ordered) == 1:
        return ordered[0]
    k = max(0, min(len(ordered) - 1, round(p * (len(ordered) - 1))))
    return ordered[k]


#: Documented heuristic (NOT a real tokenizer): ~4 characters/token, an order of
#: magnitude commonly accepted for Latin text. Used ONLY because
#: `/v1/chat/completions` of the COMMON API returns `usage` at zero today
#: (`jbr_inference/serving/router.py`, field not wired to the real backends; comment:
#: "real token counting out of scope of the fake/contract"): the harness calls the common API,
#: not the llama.cpp server directly, so it has no access to the REAL token count
#: of the GPU tokenizer. The only EXACT tokens/s measurement (real tokenizer)
#: remains the one already captured live against llama.cpp-server
#: (`docs/bench/proofs/gpu-2026-07-21.md`, ~30 real tok/s, port 8081); the throughput
#: computed here is a PROXY, explicitly labelled "approx" everywhere it
#: appears (JSON/Markdown report included).
_APPROX_CHARS_PER_TOKEN = 4


def approx_token_count(text: str) -> int:
    """Rough estimate (~4 characters/token) of the number of tokens in a
    response; never a real tokenizer count. See the `_APPROX_CHARS_PER_TOKEN` comment."""
    return max(1, round(len(text) / _APPROX_CHARS_PER_TOKEN))


# --- Running the benches (network I/O via the injected HttpClient) ------------------


def run_chat_bench(
    client: HttpClient,
    *,
    target: str,
    model_id: str,
    samples: tuple[ChatSample, ...] = DEFAULT_CHAT_SAMPLES,
) -> BenchResult:
    """Exercise `POST /v1/chat/completions` of the common API, one request per
    sample. Degrades cleanly (`status="unavailable"`) on 503
    `backend_unavailable`, never an exception that interrupts the harness.

    The timeout is configured only once, when the `client` is built
    (same pattern as
    `jbr_inference/backends/gpu/adapter.py`/`jbr_inference/backends/npu/adapter.py`),
    never replayed per request here.
    """
    result = BenchResult(target=target, model_id=model_id, task="chat", status="ok")
    for sample in samples:
        request_body: dict[str, Any] = {
            "model": model_id,
            "messages": [{"role": "user", "content": sample.prompt}],
        }
        capture = _post(client, "/v1/chat/completions", request_body)
        if capture.error == "backend_unavailable":
            result.status = "unavailable"
        elif capture.ok and capture.response is not None:
            content = capture.response["choices"][0]["message"]["content"]
            passed = any(s.lower() in content.lower() for s in sample.expected_substrings)
            capture = RequestCapture(
                capture.request, capture.response, capture.latency_s, True, passed
            )
        result.captures.append(capture)
    return result


def run_anonymize_bench(
    client: HttpClient,
    *,
    target: str,
    model_id: str,
    samples: tuple[AnonymizeSample, ...] = DEFAULT_ANONYMIZE_SAMPLES,
) -> BenchResult:
    """Exercise `POST /v1/anonymize` of the common API, one request per sample.
    Same degradation contract as `run_chat_bench` (timeout configured only once
    when the `client` is built)."""
    result = BenchResult(target=target, model_id=model_id, task="anonymize", status="ok")
    for sample in samples:
        request_body: dict[str, Any] = {"model": model_id, "text": sample.text}
        capture = _post(client, "/v1/anonymize", request_body)
        if capture.error == "backend_unavailable":
            result.status = "unavailable"
        elif capture.ok and capture.response is not None:
            detected = {e["text"].lower() for e in capture.response["entities"]}
            passed = all(
                any(expected.lower() in text for text in detected)
                for expected in sample.expected_entity_substrings
            )
            capture = RequestCapture(
                capture.request, capture.response, capture.latency_s, True, passed
            )
        result.captures.append(capture)
    return result


def _post(client: HttpClient, path: str, request_body: dict[str, Any]) -> RequestCapture:
    """Timed POST + raw capture; never raises: any network failure
    (e.g. `httpx.ConnectError` from a target that is not running) is captured as a
    failed request, not an exception that interrupts the harness."""
    started = time.perf_counter()
    try:
        resp = client.post(path, json=request_body)
    except Exception as exc:  # noqa: BLE001 - deliberately broad degradation (low-level network)
        latency_s = time.perf_counter() - started
        return RequestCapture(
            request_body, None, latency_s, ok=False, quality_passed=None, error=str(exc)
        )
    latency_s = time.perf_counter() - started
    if resp.status_code == 503:
        return RequestCapture(
            request_body,
            resp.json(),
            latency_s,
            ok=False,
            quality_passed=None,
            error="backend_unavailable",
        )
    if resp.status_code != 200:
        return RequestCapture(
            request_body,
            _safe_json(resp),
            latency_s,
            ok=False,
            quality_passed=None,
            error=f"http_{resp.status_code}",
        )
    return RequestCapture(request_body, resp.json(), latency_s, ok=True, quality_passed=None)


def _safe_json(resp: Any) -> dict[str, Any] | None:
    try:
        return resp.json()
    except Exception:  # noqa: BLE001 - best-effort capture, never blocking
        return None


# --- Configuration + orchestration --------------------------------------------------


@dataclass(frozen=True)
class BenchConfig:
    """Resolved configuration of a bench campaign; no hard-coded value
    anywhere other than the defaults documented here (aligned with
    `jbr_inference/models/registry.toml`)."""

    base_url: str = "http://127.0.0.1:8000"
    targets: tuple[str, ...] = ("gpu", "npu")
    gpu_model_id: str = "qwen2.5-7b-instruct-q4km"
    npu_model_id: str = "ner-anonymizer-fr-int8"
    fake_chat_model_id: str = "fake-chat-7b"
    fake_anonymize_model_id: str = "fake-anonymizer"
    timeout_s: float = 30.0
    out_dir: Path = Path("docs/bench/results")
    date: str | None = None


def run_bench(client: HttpClient, config: BenchConfig) -> list[BenchResult]:
    """Orchestrate the requested targets. Each target is **independent**:
    a target absent from `config.targets`, or unavailable at runtime, never
    makes the others fail."""
    results: list[BenchResult] = []
    if "gpu" in config.targets:
        results.append(run_chat_bench(client, target="gpu", model_id=config.gpu_model_id))
    if "npu" in config.targets:
        results.append(run_anonymize_bench(client, target="npu", model_id=config.npu_model_id))
    if "fake" in config.targets:
        results.append(run_chat_bench(client, target="fake", model_id=config.fake_chat_model_id))
        results.append(
            run_anonymize_bench(client, target="fake", model_id=config.fake_anonymize_model_id)
        )
    return results


# --- Aggregation + report -------------------------------------------------------------


def summarize(result: BenchResult) -> dict[str, Any]:
    """Metrics derived from a `BenchResult`, in a format ready for JSON/Markdown."""
    p50, p95 = percentiles(result.latencies_s)
    total_latency_s = sum(result.latencies_s)
    summary: dict[str, Any] = {
        "target": result.target,
        "model_id": result.model_id,
        "task": result.task,
        "status": result.status,
        "n_requests": result.n_requests,
        "n_errors": result.n_errors,
        "latency_p50_s": round(p50, 4),
        "latency_p95_s": round(p95, 4),
        "quality_passed": result.quality_passed,
        "quality_total": result.quality_total,
    }
    if result.task == "chat":
        total_tokens = sum(
            approx_token_count(c.response["choices"][0]["message"]["content"])
            for c in result.captures
            if c.ok and c.response is not None
        )
        summary["throughput_tokens_per_s_approx"] = (
            round(total_tokens / total_latency_s, 2) if total_latency_s > 0 else 0.0
        )
    else:
        summary["throughput_requests_per_s"] = (
            round(result.n_requests / total_latency_s, 2) if total_latency_s > 0 else 0.0
        )
    return summary


_METHODOLOGY_NOTE = """## Methodology

The harness calls the **common API** (OpenAI-compatible, `jbr_inference/serving/app.py`), never the backend
services directly — proof that the routing
`registry -> router -> adapter` works for both backends within the
same serving process. One HTTP request per dummy sample, latency
timed as wall-clock on the client side.

**Methodological honesty (deliberate, not an oversight)**: GPU and NPU run
**different tasks** (generative `chat` LLM vs `anonymize` encoder) — the harness
is common in its **shape** (p50/p95 latency, throughput, quality check,
raw capture), not through an **identical workload**. Throughputs are therefore **not**
comparable one-to-one: tokens/s (GPU) and requests/s (NPU) measure different
things. A **same-model cross-device** comparison is explicitly noted as
**V-next**.

The GPU throughput (`throughput_tokens_per_s_approx`) is an **estimate** (~4
characters/token, NOT a real tokenizer): the common API returns `usage` at zero
today (`jbr_inference/serving/router.py`, field not wired to the real
backends). The only **exact** tokens/s measurement (real llama.cpp
tokenizer) remains the one captured live against the GPU server
(`docs/bench/proofs/gpu-2026-07-21.md`, ~30 real tok/s) — this report references it,
it does not replace it.

**Quality** check: LLM = answer to a prompt with a known answer (e.g.
capital of a country); encoder = the expected fictitious entities (invented
name/city) are detected, regardless of the exact label (the label vocabulary
differs between the real model's IO schema and the fake backend's heuristic).

Bench data **entirely fictitious** (invented prompts + NER texts) —
never real data.
"""  # noqa: E501


def render_markdown(results: list[BenchResult], *, generated_at: str) -> str:
    """Committable Markdown report: methodology + comparison table +
    captured raw outputs (the proof, never a summary alone)."""
    lines: list[str] = [f"# Bench NPU vs GPU — {generated_at}", "", _METHODOLOGY_NOTE, ""]
    lines.append("## Comparative results")
    lines.append("")
    lines.append(
        "| Target | Task | Model | Status | Requests | Errors | p50 (s) | p95 (s) "
        "| Throughput | Quality |"
    )
    lines.append("|---|---|---|---|---|---|---|---|---|---|")
    for result in results:
        summary = summarize(result)
        throughput = summary.get("throughput_tokens_per_s_approx")
        throughput_label = (
            f"{throughput} tok/s (approx)"
            if throughput is not None
            else f"{summary['throughput_requests_per_s']} req/s"
        )
        lines.append(
            f"| {summary['target']} | {summary['task']} | {summary['model_id']} | "
            f"{summary['status']} | {summary['n_requests']} | {summary['n_errors']} | "
            f"{summary['latency_p50_s']} | {summary['latency_p95_s']} | {throughput_label} | "
            f"{summary['quality_passed']}/{summary['quality_total']} |"
        )
    lines.append("")
    lines.append("## Captured raw outputs")
    for result in results:
        lines.append("")
        lines.append(f"### {result.target} — {result.task} — {result.model_id}")
        for i, capture in enumerate(result.captures, start=1):
            lines.append("")
            lines.append(
                f"#### Request {i} (latency {capture.latency_s:.4f}s, "
                f"quality: {_quality_label(capture.quality_passed)})"
            )
            lines.append("")
            lines.append("Request:")
            lines.append("```json")
            lines.append(json.dumps(capture.request, ensure_ascii=False, indent=2))
            lines.append("```")
            lines.append("")
            lines.append("Response:")
            lines.append("```json")
            lines.append(json.dumps(capture.response, ensure_ascii=False, indent=2))
            lines.append("```")
            if capture.error:
                lines.append("")
                lines.append(f"Error: `{capture.error}`")
    lines.append("")
    return "\n".join(lines)


def _quality_label(passed: bool | None) -> str:
    if passed is None:
        return "n/a"
    return "PASS" if passed else "FAIL"


def write_report(
    results: list[BenchResult], *, out_dir: Path, date: str | None = None
) -> tuple[Path, Path]:
    """Write `<out_dir>/<date>.json` + `.md` (created if needed): a
    committable report."""
    resolved_date = date or datetime.now(UTC).strftime("%Y-%m-%d")
    generated_at = datetime.now(UTC).isoformat()
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / f"{resolved_date}.json"
    md_path = out_dir / f"{resolved_date}.md"

    payload = {
        "generated_at_utc": generated_at,
        "results": [{**summarize(r), "captures": [asdict(c) for c in r.captures]} for r in results],
    }
    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    md_path.write_text(render_markdown(results, generated_at=generated_at))
    return json_path, md_path


# --- CLI ----------------------------------------------------------------------------


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=("Common bench harness for latency/throughput/quality: GPU vs NPU, common API.")
    )
    parser.add_argument(
        "--base-url",
        default="http://127.0.0.1:8000",
        help=(
            "URL of the already running common API (jbr_inference.serving.app:app), "
            "not the backend services directly."
        ),
    )
    parser.add_argument(
        "--targets",
        nargs="+",
        default=["gpu", "npu"],
        choices=["gpu", "npu", "fake"],
        help="Targets to exercise, each independent (an unavailable target degrades cleanly).",
    )
    parser.add_argument("--gpu-model", default="qwen2.5-7b-instruct-q4km")
    parser.add_argument("--npu-model", default="ner-anonymizer-fr-int8")
    parser.add_argument("--out-dir", default="docs/bench/results")
    parser.add_argument("--date", default=None, help="Default: today's UTC date (YYYY-MM-DD).")
    parser.add_argument("--timeout-s", type=float, default=30.0)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    config = BenchConfig(
        base_url=args.base_url,
        targets=tuple(args.targets),
        gpu_model_id=args.gpu_model,
        npu_model_id=args.npu_model,
        timeout_s=args.timeout_s,
        out_dir=Path(args.out_dir),
        date=args.date,
    )

    client = httpx.Client(base_url=config.base_url, timeout=config.timeout_s)
    try:
        results = run_bench(client, config)
    finally:
        client.close()

    for result in results:
        summary = summarize(result)
        throughput = summary.get(
            "throughput_tokens_per_s_approx", summary.get("throughput_requests_per_s")
        )
        print(
            f"[{summary['target']}/{summary['task']}] status={summary['status']} "
            f"n={summary['n_requests']} errors={summary['n_errors']} "
            f"p50={summary['latency_p50_s']}s p95={summary['latency_p95_s']}s "
            f"throughput={throughput} "
            f"quality={summary['quality_passed']}/{summary['quality_total']}"
        )

    json_path, md_path = write_report(results, out_dir=config.out_dir, date=config.date)
    print(f"Report written: {json_path} / {md_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
