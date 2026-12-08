# Changelog

## Unreleased

### Added

- Continuous batching in `serius serve` (`--max-batch`, `--max-waiting`, `--slot-timeout`) with `LlamaGenScheduler`.
- CUDA graph decode for dense FP16 and mixed packed/dense layouts; fused Mx1 batched GPU decode (`llama_decode_batch`).
- Chunked prefill over cached KV + cross-request prefix reuse; batched prefill in `prefill_llama`.
- JSON Schema grammar-constrained decoding via `response_format` (`src/infer/json_grammar.*`).
- WebSocket streaming endpoint (`serius serve --ws-port`).
- Hybrid RAG (`SERIUS_EXPERIMENTAL_RAG=ON`): `serius rag` command + `/v1/rag/*` endpoints.
- Fit-based partial GPU offload (`--gpu-layers auto`) and load-time requant (`--requant q41|q40`).
- Windows packaging: `scripts/package.ps1` (ZIP + WiX MSI, SHA-256, optional code signing) and one-line `scripts/install.ps1`.
- Web UI (`ui/`) served by `serius serve --ui`; multi-model runtime registry (`/v1/models/load`, `DELETE /v1/models/{id}`).
- Server metrics: active/waiting slot gauges, cancelled/timed_out/rejected counters, JSON `/metrics`.

### Changed

- LLaMA decode KV cache defaults to FP16 (`k16`/`v16`); `SERIUS_KV_FP32=1` forces FP32 (~0.5–1 GB saved on 7B+ models).
- Batched prefill enabled in `prefill_llama`; `SERIUS_PREFILL_BATCH=1` still available.

### Fixed

- OpenAI error-shape parity and dedicated user-param errors; input guardrails on `/v1/completions`.
- `serius serve` fails fast when the port is already in use.
- GGUF loader: `defer_dense_params` applied with tokenizer/config present (avoids ~30 GB transient RAM).
- Degenerate batched prefill: `Tensor` host/device sync bugs (`syncToHost` on read accessors, GPU invalidation on CPU writes).
- BLAS dispatch with non-contiguous operands (strided/transpose views materialized correctly).
- Speculative decoding correctness (target verification position, no early-stop after rejection, exact acceptance rate).
- Real BOS/EOS ids from GGUF metadata; correct stop on `<|im_end|>`.

## Older entries

- Integrate upstream changes and the Fase 9/10 feature work.
- Resolve build integration, CPU backend, and GGUF loader compatibility issues.
- Fix DataLoader batch generation and padding for incomplete sequences.
- Use compiler-specific optimization/debug flags and valid MSVC warning options in CMake.
- Validate Flash Attention inputs, configure forward tile sizes, benchmark CUDA configurations, and test numerical parity.
- Bootstrap NCCL unique IDs on rank 0 and distribute them across initialized MPI ranks.
- Validate the merged Debug build and CTest suite (200 tests, 0 failures).
