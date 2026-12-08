# Changelog

Cronologia ad alto livello delle modifiche principali a **TheSeriusProject**.

> Nota: questa pagina parte da una versione retroattiva; per ora le date sono indicative.

---

## [Unreleased]

### Added

- **Web UI** (`ui/`): chat browser servita dal server C++ (`--ui`), streaming SSE, impostazioni (temperature, top_p, top_k, max_tokens, system prompt), pannello Models per load/unload a runtime, persistenza `localStorage`, markdown minimale.
- **Multi-modello a runtime**: registry `LoadedModel` con KV cache e tokenizer per modello; `POST /v1/models/load` (path locale o `hf://repo` + `quant`), `DELETE /v1/models/{id}`; load in parallelo all'inference (`load_mutex_` separato da `inference_mutex_`).
- **KV cache persistente** in chat: riuso del prefisso quando il prompt è un'estensione esatta del turno precedente.
- **BOS/EOS reali**: `BPETokenizer::bos_id()/eos_id()` popolati dalle metadata GGUF; stop corretto su `<|im_end|>`/EOS.
- Env: `SERIUS_PREFILL_BATCH=1` (prefill batched opt-in), `SERIUS_KV_FP32=1`, `SERIUS_GGUF_ROPE_PERM=0` (diagnostica), `SERIUS_NO_AVX512`, `SERIUS_NO_QUANT`, `SERIUS_NO_FUSE`, `SERIUS_PROF`, `SERIUS_GPU_TIME`.
- **KV cache FP16 di default** nel path LLaMA decode (legge `k16`/`v16`); `SERIUS_KV_FP32=1` per forzare lo store FP32. Risparmio ~0.5–1 GB su modelli 7B+.
- Test: `BatchedVsSequentialPrefill` e `LLaMARealGGUFTest` (parità batched-vs-sequential su GGUF reale, `SERIUS_TEST_GGUF` per cambiare modello); `ServerTest.MultiModelRegistry`.
- Documentazione iniziale:
  - `README.md` arricchito con panoramica, quick start e struttura del codice.
  - Prima versione delle pagine in `docs/`:
    - `getting-started.md`
    - `installation.md`
    - `architecture.md`
    - `api-reference.md` (WIP)
    - `cli-reference.md` (WIP)
    - `configuration.md` (WIP)
    - `supported-models.md` (design)
    - `troubleshooting.md`
    - `contributing.md`
    - `changelog.md`
- **CUDA graph decode su GPU**: graph catturato per layout dense FP16 e mixed packed/dense (F4/F4b); fused Mx1 batched GPU decode per il continuous batching (`llama_decode_batch`).
- **Chunked prefill** in `serius serve`: prompt lunghi processati a chunk sul KV cache esistente, con riuso cross-request del prefisso comune tra richieste.
- **Grammar-constrained decoding**: `response_format` con `json_schema` accetta JSON Schema (subset documentato in `src/infer/json_grammar.*`); il scheduler propaga lo stato grammar per slot.
- **WebSocket streaming**: endpoint WS in `serius serve --ws-port` per streaming token alternativo a SSE.
- **Soak notturno** (`scripts/soak_nightly.ps1`): parametri `-MaxBatch`/`-MaxWaiting`/`-SlotTimeoutMs` per esercitare il continuous batching sotto stress.
- **CUDA graph nel continuous batching**: `llama_decode_batch` instrada i decode step con una sola sequenza attiva (m==1) al path singolo con CUDA graph (~5x più veloce dell'eager); `gen_scheduler` non disabilita più i graph globalmente — restano disattivi solo con ≥2 scheduler attivi (multi-modello) o `SERIUS_NO_GRAPH=1`.
- **Packaging Windows**: `scripts/package.ps1` produce ZIP portable + MSI WiX (con checksum SHA-256 e firma-code opzionale); `scripts/install.ps1` è l'installer one-liner.

### Changed

- Migliorata la descrizione del progetto nel `README.md`.

### Fixed

- **Batched prefill degenere**: root cause in `Tensor` — accessor host restituivano dati senza `syncToHost()` dopo matmul CUDA (>1M FLOP) e le scritture CPU non invalidavano la copia GPU. Risolto con sync esplicita + invalidazione. Parità verificata su GGUF reale (logits max_diff ~0.003 a parità di pesi).
- Chat web: prompt ora include tutta la conversazione in ChatML (prima solo l'ultimo messaggio); stop token errato per Qwen (EOS hardcoded); errori SSE mostrati in UI; abort durante lo streaming; messaggi di errore `system` non più inviati al modello.
- Loader GGUF/safetensors: hardening contro input malformati.
- `static_files.cpp`: fix compilazione Windows (`wchar_t` preferred_separator).
- **Continuous batching** in `serius serve`: `--max-batch N` decodifica fino a N slot concorrenti per modello LLaMA via `llama_decode_batch` e `LlamaGenScheduler` (`src/server/gen_scheduler.*`); `--max-waiting` (coda, 503 oltre il limite) e `--slot-timeout` (timeout per richiesta). `1` = percorso serializzato legacy.
- **Partial GPU offload fit-based**: `--gpu-layers auto` (default) sceglie il più grande prefisso di layer che entra in VRAM libera quando il modello intero non ci sta (`plan_partial_gpu_layers`); `0` disattiva, `N` forza. Loader GGUF packed-only (`defer_dense_params`) evita le copie FP32 dense.
- **Requant a load-time**: flag `--requant q41|q40` in `serius chat`/`generate`/`eval` (mappa su `SERIUS_REQUANT`) — riconverte i pesi Q8_0 in Q4_1/Q4_0 per decode più veloce (~2x tok/s misurato su Qwen2.5-3B Q8_0→Q4_1).
- **RAG ibrido** (`SERIUS_EXPERIMENTAL_RAG=ON`): `TextChunker`, BM25 + ricerca vettoriale con fusione RRF in `experimental/rag/`; nuovo comando `serius rag` (index/query/list/remove/clear); endpoint `POST/GET/DELETE /v1/rag/*` e campo `"rag"` in `/v1/chat/completions` via `serius serve --rag`.
- **Metriche server** ampliate: gauge `llm_active_requests`, `llm_scheduler_running_slots`/`llm_scheduler_waiting_slots`, counter cancelled/timed_out/rejected; `/metrics` risponde anche JSON con `Accept: application/json`.

### Fixed

- **Parità errori OpenAI**: shape errori standard (`error.message`/`type`), errori dedicati su parametri utente non validi; input guardrails applicati anche a `/v1/completions`; test E2E Fase 56 estesi.
- `serius serve` fallisce subito se la porta è già in uso (prima falliva in modo poco chiaro dopo il bind).
- **GGUF loader**: `defer_dense_params` ora applicato anche quando `tokenizer.json`/`config.json` sono presenti — evita picchi transienti di ~30 GB in RAM durante il load.
- **BLAS dispatch con operandi non contigui**: `matmul`/`matvec`/`batched_matmul` raccoglievano male view strided/transpose (indici `i*lda+k` assunti unitari); ora gli operandi vengono materializzati in contigui e il risultato copiato indietro in `C` se serve.
- `Tensor`: accessor e marker di dirty allineati al nuovo path contiguo (vedi sopra).

### Removed

- `src/transformer/block_optimized.cpp` e `tests/test_hybrid_quant.cpp`: dead code (definizioni duplicate / test non-gtest), eliminati.
- Test: conversione a gtest di `test_hybrid_quant` rimossa; `test_cuda` registrato via `gtest_discover_tests`; piano di strictness in `todo/test_strictness_plan.md`.

---

Versioni future verranno aggiunte man mano che il progetto rilascia milestone significative.

