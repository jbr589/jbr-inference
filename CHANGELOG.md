# Changelog

All notable changes to this project are documented in this file.
The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project adheres
to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.1.2] - 2026-12-05

### Changed

- All published text is now in English: code comments, docstrings, documentation, tests and the bench report
  generator. Behaviour, option names and public identifiers are unchanged.
- The `message` of HTTP error responses and the log messages are now in English. This is visible to a client that
  compares the text; the error `code` values are unchanged. For example, the admin `Origin` guard now answers
  `"Access denied: the Origin header is missing or non-loopback (fail-closed)."`, and a started download answers
  `"Download started for …"`.
- The `--help` texts of `jbr_inference/backends/npu/convert_model.py` and `jbr_inference/bench/runner.py` are in
  English.
- The labels of the generated bench report are in English ("Methodology", "Comparative results", "Captured raw
  outputs", table headers, "Request" / "Response" / "Error" lines, per-request latency and quality labels).
- The descriptive notes of `jbr_inference/models/registry.toml` are in English, and so are the `quant_policy` and
  `note` texts the management API writes into the registry for a downloaded model.
- Version of the package and of the served application is now `0.1.2`.

### Documentation

- The bench proofs under `docs/bench/proofs/` and the bench report `docs/bench/results/2026-07-21.md` are
  translated; the outputs they record are reproduced as captured, and the JSON results are unchanged.
- French inputs are kept verbatim where they are data rather than prose: the bench samples and the NER test
  inputs, because the NER model is French-language.

## [0.1.1] - 2026-12-04

### Changed

- Version of the package and of the served application is now `0.1.1`.

### Removed

- `scripts/npu/spike_probe_static_seqlen128.py`, the throwaway probe of the NPU spike; it remains readable
  in the `v0.1.0` tag. `docs/npu/SPIKE.md` no longer points at it as a file of the tree.

## [0.1.0] - 2026-12-04

### Added

- OpenAI-compatible HTTP API (`GET /v1/models`, `POST /v1/chat/completions` with optional SSE streaming,
  `POST /v1/anonymize`) served by an ASGI application.
- Model-to-backend registry (`jbr_inference/models/registry.toml`) and a router that never couples one
  backend to another.
- Deterministic in-memory `fake` backend: the API runs with no GPU, no NPU and no model download.
- GPU backend: adapter and lifecycle manager for a local llama.cpp server (CUDA), optional `gpu` extra.
- NPU backend: OpenVINO service for a static-shape token-classification encoder, with a conversion script,
  optional `npu` extra.
- Optional management API (model switch, download, deactivate), mounted only when
  `JBR_INFERENCE_ENABLE_ADMIN=1`, with a fail-closed `Origin` guard.
- Benchmark harness that drives the common API, with committed execution proofs and one result set.
