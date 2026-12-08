# Roadmap "pronto per il cliente" — 2026-12-06

Analisi di prontezza commerciale (client-readiness) del progetto, prodotta
da una revisione completa del repo (README, audit stub/gap, roadmap prodotto,
benchmark, stato git). Documento di handoff: qualunque sessione futura riprende
da qui.

Baseline performance: `BENCHMARKS.md` (confronto diretto vs llama.cpp,
RTX 3060 Laptop 6GiB + i9-11900H).

---

## 1. Cosa c'è già (punti di forza da vendere)

- Inference LLaMA/Qwen GGUF end-to-end: 17 dtype quantizzati, CUDA graph
  decode, batched prefill (default ON), partial offload `--gpu-layers`,
  KV cache dinamica, prefix cache cross-request, grammar decoding JSON Schema.
- Server OpenAI-compatibile: chat/completions/embeddings, SSE, WebSocket,
  multi-modello a runtime (`/v1/models` CRUD, `hf://`), UI web integrata.
- Decode GPU **paritario o superiore a llama.cpp** sui modelli testati
  (0.5B Q4_K_M 469.7 vs 368.7 tok/s; 1.5B 91.7 vs 91.3; SmolLM2 Q4_0
  653 vs 567.8).
- Continuous batching implementato (`gen_scheduler` + `llama_decode_batch`,
  kernel M×1 `gemv_quant_vec_h_batch`, graph-per-slot path).
- Packaging reale: MSI installer, ZIP portable, `install.ps1/sh`,
  Docker multi-stage, k8s manifests, Grafana dashboard, CI GitHub Actions.
- Stack "from scratch" completo (autograd, training, AWQ/GPTQ, distributed
  come libreria, MCP, hub) — differenziazione didattica/ricerca.
- Aree didattiche onestamente isolate in `experimental/` (opt-in CMake).

---

## 2. Gap verso un cliente — per area

### 2.1 Performance (blocco più grande)

| Area | Stato | Gap |
|------|-------|-----|
| Decode GPU | ~1.0x llama.cpp | OK — da mantenere con regression bench |
| Prefill GPU | 0.27-0.37x llama.cpp | Batched GEMM immaturo; TTFT alto su prompt lunghi |
| Decode CPU | ~0.26x llama.cpp (SmolLM2 18 vs 67 tok/s) | **Blocker**: kernel GEMV quantizzati molto meno ottimizzati; loop ggml-style raggiunto solo parità vs path attuale, non vs llama.cpp |
| Serving throughput | batching GPU eager ~5x più lento del graph decode | Kernel M×1 aggiunti (2026-12-05) ma throughput aggregato da misurare; nessun confronto con vLLM/TensorRT-LLM |
| Partial offload | Funzionante, ~metà layer punto dolce | Path di fallback; copertura CUDA graph parziale |

### 2.2 Serving e produzione

- `/metrics` in JSON, **non formato Prometheus** — esiste exporter Prometheus
  text in `InferenceMetrics` (fase 28) ma non esposto via HTTP.
- Parità OpenAI residua (checklist `piano_residuo` 3.3): `logprobs`,
  `n>1`, `response_format` completo, `usage` accurato, errori standard —
  verifiche live pendenti.
- **Nessuna auth/rate-limit/HTTPS/multi-tenant** sul server inferenza —
  single-user di fatto.
- Distributed (TP/PP) esiste come libreria: **nessun launcher
  multi-processo** (env `RANK`/`WORLD_SIZE` o file-store, wiring in
  `serve`/`generate`) — inutilizzabile da cliente senza scrivere codice.
- `src/server/batcher.{h,cpp}` = codice morto (`ContinuousBatcher` mai
  chiamato) — rimuovere o documentare.

### 2.3 Copertura modelli

- Solo architetture LLaMA/Qwen-like via GGUF/safetensors. Mistral, Phi,
  Gemma, architetture MoE GGUF reali (Mixtral/DeepSeek) non coperti.
- Vulkan/Metal rimossi: su Mac e GPU non-NVIDIA nessun offload.
- GGUF dtype non supportati (IQ1-IQ3 families, MXFP4, NVFP4, F8) falliscono
  esplicitamente — ok, ma da comunicare chiaramente in docs.

### 2.4 Maturità e fiducia

- Versione 0.x, API C++ in evoluzione — ok come "engine", ma manca:
  - **C API o binding** (Python/Node) per integrazione in stack cliente
  - Release stabili con semver (MSI/ZIP esistono in `dist/` ma **release
    GitHub non ancora pubblicata** — `install.ps1` punta a URL release)
- `todo/` marca quasi tutto `[x]` incluse aree didattiche — tracker non
  distingue "implementato" da "implementato a scopo dimostrativo"
  (mitigato da `docs/experimental.md` + marker `// EXPERIMENTAL`).
- Working tree root: ~54 artefatti locali (log `.txt`, report placeholder)
  non committati ma presenti — pulizia opportunistica.
- `docs/` ancora parzialmente WIP; manca guida "production deployment"
  (auth, TLS, scaling, failover) — Docker/k8s c'è ma senza hardening.

### 2.5 Commerciale

- Model hub: auth JWT disabilitata (richiede OpenSSL); esiste solo auth
  file-based — se il hub è parte dell'offerta va risolto.
- Nessun documento posizionamento/licenza per uso commerciale (Apache 2.0
  ok, ma va dichiarato).
- MCP HTTPS non supportato senza OpenSSL.

---

## 3. Piano d'azione

Ordine per impatto/dipendenze. **Le fasi A e B si alternano** (decisione
del 2026-12-06: target sia GPU server che CPU/edge) — non sono seriali.
Ogni item ha verifica.

### Fase A — Performance CPU (impatto cliente più alto)

| # | Task | Note | Verifica |
|---|------|------|----------|
| A1 | Profilare e attaccare il collo CPU residuo | MLP ~50-66% forward, lm_head ~17-21%, attention ~12%. Candidati: GEMV Q4_1/Q8_0 pairing, lm_head packed, attention CPU | `SERIUS_PROF=1`, tok/s su Qwen2.5-0.5B Q4_K_M `--gpu cpu`, target ≥0.5x llama.cpp |
| A2 | Valutare path int-dot Q8_0 di default | Misura micro-bench +11% e2e; e2e reale da confermare a sistema scarico | A/B tok/s identico prompt, output identico |
| A3 | Kernel AVX-512 VNNI su CPU con VNNI reale | `SERIUS_VNNI=1` opt-in; su Sapphire Rapids+ potrebbe vincere — test su HW diverso | micro-bench + e2e |
| A4 | ~~loop ggml-style~~ | **FATTO 2026-12-06**: parità interna, non vs llama.cpp | — |

### Fase B — Serving serio

| # | Task | Note | Verifica |
|---|------|------|----------|
| B1 | ~~Misurare throughput batching GPU reale~~ | **FATTO 2026-12-06** (SmolLM2-135M Q4_0, RTX 3060, prompt distinti, 64 tok/req; contesa soak utente su GPU): `--max-batch 1`+graph: ~295 tok/s singolo, ~382 tok/s aggregato @8 req; `--max-batch 8`: ~61 tok/s singolo (**-79%**: niente CUDA graph), ~405-640 tok/s aggregato @8 req con fairness perfetta. **A/B `SERIUS_NO_BATCH_GEMV=1`**: disabilitando il fused M×1 l'aggregato @8 crolla a ~63-66 tok/s (8s per 512 tok — fallback eager per-slot **serializza** le slot) → il fused path era attivo ed è ~**8-10x** più veloce dell'eager. Batched vs seriale-graph: ~1.1-1.7x aggregato a 8 conc. **Problema M=1 RISOLTO 2026-12-06**: `llama_decode_batch` instrada m==1 a `llama_forward_single_token` (CUDA graph); `gen_scheduler` non disabilita più i graph — `graphs_disabled()` li spegne solo con ≥2 scheduler (multi-modello) o `SERIUS_NO_GRAPH=1`. Verificato: N=1 con `--max-batch 8` = ~332-392 tok/s (era ~57-61), N=8 = ~465 tok/s. Riverificare a sistema scarico | ✅ numeri in `BENCHMARKS.md` |
| B2 | ~~Esporre metriche Prometheus~~ | **FATTO**: `GET /metrics` espone `InferenceMetrics::prometheus_text()` di default (JSON con `Accept: application/json`), incl. `llm_requests_rate_limited_total` | `curl /metrics`, `ServerTest.HealthAndPrometheusMetrics` |
| B3 | ~~Parità OpenAI residua~~ | **FATTO (2026-12-08)**: `logprobs`, `response_format` (con `json_schema` grammar), `usage`, errori standard, e multi-choice `n` (`1..16`, stream e non-stream) su chat e completions | `ServerTest.*` (21/21 verdi) |
| B4 | Auth + rate limit + HTTPS (opzionale) | **FATTO auth + rate limit (2026-12-08)**: `--api-key`/`SERIUS_API_KEY` (Bearer + X-API-Key su HTTP/WS, 401 OpenAI), `--rate-limit-rps`/`--rate-limit-burst` token-bucket (429 + `Retry-After` + metriche). TLS resta via reverse proxy | `ServerTest.ApiKeyAuthHttpAndWs`, `RateLimitTokenBucket` |
| B5 | ~~Launcher distributed multi-processo~~ | **BACKLOG futuro** (decisione 2026-12-06): non nel percorso critico | TP/PP 2 rank su Linux+NCCL |
| B6 | ~~Rimuovere `src/server/batcher.{h,cpp}`~~ | **FATTO**: rimosso | build verde, grep zero ref |

### Fase C — Copertura modelli

| # | Task | Note | Verifica |
|---|------|------|----------|
| C1 | ~~Audit `model_type` GGUF più comuni~~ | **FATTO 2026-12-06**: loader non ha whitelist — legge `general.architecture` e passa; il path inferenza è hardcoded LLaMA-family (tensor naming `blk.N.attn_q/k/v`, `ffn_gate/up/down`, RMSNorm+SwiGLU+RoPE pieno). **Supportati**: LLaMA2/3, Qwen2/2.5, Mistral CPU con sliding window integrata (CUDA ancora da fare). **Small delta**: Yi/InternLM/SmolLM (stesso naming), Phi (partial rotary + RoPE scaling). **Large delta**: Gemma/Gemma2 (GeLU+LayerNorm+softcap+emb scale), MoE GGUF (Mixtral/DeepSeek/Qwen-MoE: tensor `ffn_*_exps` + `ffn_gate_inp` router), Falcon/GPT-NeoX/GPT-J/Command-R/Granite (naming+attn diversi) | ✅ audit completo |
| C2 | Architetture LLaMA-like: Mistral, Gemma, Phi | Mistral CPU: sliding window integrata; GGUF 7B Q4_K_M carica e genera, ma l'output semanticamente insufficiente resta da risolvere; CUDA sliding window non integrata. Gemma2 2B Q4_K_M e Phi-3 Mini Q4 ora caricano e generano su CPU. Gli ID del prompt Gemma2 coincidono con llama.cpp, ma la prima predizione diverge (`UnityEditor` invece di `4`) anche senza cache KV FP16, con testa d'uscita densa e senza GEMM quantizzata del prefill. Phi-3 ha risposto correttamente a un probe aritmetico dopo la correzione SentencePiece; validazione più ampia pendente. CUDA Gemma2 è rifiutato esplicitamente | carica + genera GGUF reale per ciascuna; risolvere e confrontare la semantica Gemma2; ampliare probe Phi-3; CUDA Mistral resta aperto |
| C3 | MoE GGUF reale (Mixtral/DeepSeek/Qwen-MoE) | Oggi MoE solo didattico JSON; serve router top-k + expert dispatch nel path packed GGUF | modello MoE GGUF end-to-end |
| C4 | ~~Decisione Metal/Vulkan~~ | **BACKLOG futuro** (decisione 2026-12-06): nessun hardware ora | — |

### Fase D — Maturità release

| # | Task | Note | Verifica |
|---|------|------|----------|
| D1 | Pubblicare release GitHub 0.1.0 | `dist/` ha MSI+ZIP; `install.ps1` punta a release URL | install.ps1 end-to-end su Windows pulito |
| D2 | ~~C API + binding Python~~ | **FATTO (2026-12-08)**: `include/serius/serius.h` + `src/c_api/serius_c.cpp` (`serius_c.dll`/`.so`), SDK Python `bindings/python/` (`SeriusModel`/`SeriusContext` ctypes + `SeriusClient` HTTP OpenAI-compat) | `CApiTest` 2/2 + `test_serius_sdk.py` 3/3 verdi |
| D3 | Semver + policy di rilascio | Definire cosa è stabile; CHANGELOG già aggiornato | tag `v0.1.0` |
| D4 | Guida production deployment | `docs/` + k8s hardening (TLS, auth, resource limits) | doc review |
| D5 | Pulizia working tree | Log/report placeholder root, artefatti non tracciati | `git status` pulito |
| D6 | Allineare `todo/task.md` | Distinguere "core" da "sperimentale"; le aree `[x]` didattiche vanno marcate | review tracker |

### Fase E — Commerciale

| # | Task | Note | Verifica |
|---|------|------|----------|
| E1 | OpenSSL opzionale per hub JWT + MCP HTTPS | `SERIUS_USE_OPENSSL` CMake flag | auth JWT end-to-end |
| E2 | Posizionamento/licenza | Doc "licensing & commercial use" (Apache 2.0) | pagina docs |
| E3 | Benchmark pubblici continuativi | `check_perf_regression.py` in CI; pagina benchmark | CI verde con soglia |

---

## 4. Metriche di successo "vendibile" (aggiornate)

- Decode GPU ≥ 0.9x llama.cpp stesso HW — **quasi raggiunto** (~1.0x).
- CPU decode ≥ 0.5x llama.cpp stesso HW — **NON raggiunto** (~0.26x).
- Prefill GPU ≥ 0.6x llama.cpp — **NON raggiunto** (~0.3x).
- Serving: ≥4 req concorrenti con batching GPU senza regression vs seriale
  — **da misurare** (Fase B1).
- Parità OpenAI: 100% checklist 3.3 verde — **parziale**.
- Release `v0.1.0` pubblicata + `install.ps1` funziona — **pending**.
- `serius serve` + installer su Windows pulito — **quasi** (serve release).
- Zero crash soak 30min; `ctest -j8` verde — **da riverificare**.

---

## 5. Decisioni del proprietario — 2026-12-06

1. **Target cliente**: **entrambe a turni** — GPU server (CUDA) e
   CPU-only/edge hanno la stessa priorità; le fasi A e B si alternano
   invece di essere seriali.
2. **Architetture modello**: **caricare tutti i modelli open-source** —
   Fase C diventa requisito: copertura generica GGUF/HF oltre
   LLaMA/Qwen (Mistral, Phi, Gemma, architetture MoE GGUF reali).
3. **Mac/Metal**: **piano futuro** — nessun hardware ora; tenere C3
   come item backlog, non nel percorso critico.
4. **Distributed multi-GPU**: **futuro** — B5 resta backlog; il launcher
   multi-processo non è nel percorso critico.
5. **Binding/API**: **tutti** — C API + binding Python + OpenAI-compat
   HTTP (già esistente). D2 si espande.

### Impatto sulle priorità

- **Percorso critico** (alternato GPU/CPU): A1-A3 (CPU perf) ↔ B1-B3
  (serving GPU: batching misurato, Prometheus, parità OpenAI).
- **Fase C ora prioritaria**: "tutti i modelli open-source" richiede un
  audit delle architetture GGUF più diffuse (vedi sotto) prima di
  implementare — non tutte sono LLaMA-like.
- **Backlog futuro** (non critico): C3 Metal, B5 distributed launcher,
  E1 OpenSSL hub JWT (se il hub è parte dell'offerta).

### Nota su "tutti i modelli open-source" (Fase C — scope realistico)

Il GGUF ecosystem copre centinaia di architetture. Le famiglie più
diffuse e il loro scostamento da LLaMA/Qwen:

| Famiglia | Esempi | Scostamento da LLaMA |
|----------|--------|----------------------|
| LLaMA-like | LLaMA 2/3, Qwen 2/2.5, Mistral, Gemma, Phi | Basso: stesso schema (RMSNorm, RoPE, GQA, SwiGLU); differenze = tokenizer, `model_type`, particolari layer (es. Gemma sliding+global, Phi partial rotary) |
| MoE GGUF | Mixtral, DeepSeek-V2/V3, Qwen-MoE, gpt-oss | Medio: serve router top-k + expert FFN dispatch nel path packed GGUF |
| Altri | Falcon, GPT-NeoX, GPT-J, StableLM, Command-R | Medio-alto: attention variant, activation, pos-encoding diversi |

Approccio suggerito: **audit dei `model_type` GGUF più comuni** →
classificare per delta architetturale → implementare per famiglie,
non per modello. Obiettivo minimo credibile: tutte le architetture
"LLaMA-like" (Mistral/Gemma/Phi inclusi) + MoE; il resto è backlog.
