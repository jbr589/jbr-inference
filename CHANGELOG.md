# Changelog

All notable changes to this project are documented in this file.
The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project adheres
to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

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
