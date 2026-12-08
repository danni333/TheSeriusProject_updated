# Roadmap "prodotto vendibile" — 2026-11-23

Stato corrente e lavoro rimanente per portare TheSeriusProject a prodotto
reale. Documento di handoff: qualunque agente (o sessione futura) riprende
da qui. Baseline misurata in `BENCHMARKS.md` (confronto diretto vs llama.cpp).

## Stato attuale (verificato)

- Decode GPU pienamente competitiva: parità o meglio di llama.cpp sui modelli
  testati (Qwen2.5-0.5B Q4_K_M 469.7 vs 368.7 tok/s; 1.5B 91.7 vs 91.3;
  SmolLM2-135M Q4_0 653 vs 567). CUDA graph + pesi packed quant.
- KV cache GPU dinamica (cap iniziale 1024, crescita ×2, recapture graph).
- Partial offload `--gpu-layers N` funzionante in `chat`/`generate`/`serve`
  (ibrido GPU-prefix/CPU-suffix, corretto ma ~0.3 tok/s sul 1.5B — **rotto
  di fatto, priorità alta: sistemare o mascherare** — vedi item 4).
- Batched prefill ON di default con test di parità; `SERIUS_PREFILL_BATCH=0`
  per forzare il path per-token.
- Server: listener con rebind su errore, ops port separata, `/v1/models`
  CRUD + `GET /v1/models/{id}` già implementato (server.cpp:675).
- Moduli sperimentali spostati in `experimental/` (opt-in CMake).
- GGUF loader: enum GGMLType completo (IQ/TQ/MXFP4/NVFP4/F8), check
  required-tensors, `qmap` QuantWeight per decode packed.

## Gap misurati vs llama.cpp (stesso HW: RTX 3060 Laptop 6GiB + i9-11900H)

| Area | Serius | llama.cpp | Rapporto |
|------|--------|-----------|----------|
| Decode GPU | vedi BENCHMARKS.md | — | ~1.0x (parità) |
| Prefill GPU | ~5-8k tok/s | ~19-24k tok/s | 0.27-0.37x |
| Decode CPU | 17.8 tok/s (SmolLM2 Q4_0) | 67.4 tok/s | 0.26x |

## Todo — in ordine di impatto

### 1. CPU decode: riverificare + ottimizzare GEMV Q4_K [PRIORITÀ]
- **Fatto (2026-11-23)**: `q4k_row_avx512` implementato in
  `src/blas/matvec_quant.cpp` e instradato in `pick_row_fn` per
  `QuantType::Q4_K`. Verificato con test standalone (err ~1e-8, ~2-5x
  vs AVX2) e build ninja verde.
- **Misura CPU post-kernel**: Qwen2.5-0.5B Q4_K_M `--gpu cpu` =
  **6.8 tok/s** (48 token) — nel range storico 1.9-8. Il modello è
  quasi tutto Q4_1/Q8_0 (in=896 non è multiplo di 256 → Q4_K convertito
  in Q4_1 dal loader), quindi il kernel Q4_K ha impatto limitato qui.
  **Il collo di bottiglia CPU reale è altrove**: candidati = GEMV
  Q4_1/Q8_0 (già AVX-512 ma forse non row2-paired), lm_head
  (vocab 151936×896 ≈ 136M parametri — ~25% del modello, gira a ogni
  token), attention CPU, o mancanza di thread-pool persistente.
  Profilare con `SERIUS_PROF=1` (breakdown `[prof]` ogni 300 token:
  qkv/o/gateup/down/lm) per identificare il componente dominante.
- **Profiling `SERIUS_PROF=1` (Qwen 0.5B Q4_K_M, 310 token)**: MLP
  (gate_up+down) = **66%** del forward (~57ms/token), lm_head ~17.5ms
  (21%), attention ~12ms (13%). Bandwidth efficace ~2.8GB/s vs ~30GB/s
  disponibili → kernel latency-bound, non memory-bound.
- **Test effettuati**: `SERIUS_INTDOT=1` → 5.5 tok/s (peggio di 6.8
  baseline, int8-dot non aiuta qui); `OMP_NUM_THREADS=1` → 1.0 tok/s
  (OpenMP funziona, scala ~7-10x). Q4_K AVX-512 ha impatto limitato su
  questo modello (in=896 non multiplo di 256 → Q4_K→Q4_1 nel loader).
- **Tentativo row2-pairing (2026-11-23, RISULTATO NEGATIVO)**:
  implementati `q41_row2_avx512`/`q80_row2_avx512` (schema di
  `q40_row2_avx512`: 8 accumulator per riga, x condiviso, 2 stream di
  pesi). Correttezza verificata standalone (~1e-8 con metrica
  sum_abs), ma micro-bench A/B (`bench_row2` vs `bench_norow2`,
  oggetti separati) ha mostrato **Q8_0 ~60-100% più lento** a
  in=2048 e Q4_1 neutro/peggiore — probabilmente register pressure
  (16 zmm acc + dequant temps → spill). **Rimosso**; dispatch
  ripristinato a Q4_0-only. Non riprovare senza profilo
  (VTune/perf) o con kernel a 16 acc/riga.
- **Contesa attiva**: durante queste misure girava `serius stress -t
  soak -d 14400` (soak 4h, 4 user) + `serius serve` su porta 8080 —
  i benchmark sono rumorosi; le conclusioni negative sopra sono su
  segnali grandi (>50%), i neutri vanno riverificati a sistema scarico.
- **Q4_K int-dot implementato (2026-11-23, opt-in)**:
  `q4ki_row_avx512` in `matvec_quant.cpp` — maddubs su 64 weight/coppia
  di sub-blocchi, scale/min 6-bit via `q4k_scale_min`, correzione
  `-dmin*m6*xq.c`. Dispatch `SERIUS_INTDOT=1` esteso a Q4_K (richiede
  in%256==0, solo AVX-512; altrimenti ricade su fp_path). Correttezza
  verificata vs riferimento fp64 (err ~1e-3 = errore attivazione int8,
  atteso). **Micro-bench: ~25-35% PIÙ LENTO del kernel fp32 AVX-512**
  (0.88 vs 1.17 ms, in=4864) — le riduzioni orizzontali per sub-blocco
  e la mancanza di VNNI su Rocket Lake lo penalizzano. Lasciato opt-in:
  su CPU con AVX512-VNNI (Sapphire Rapids+) potrebbe vincere —
  ricentare lì.
- **Q8_0 int-dot implementato (2026-11-24, opt-in)**:
  `q80i_row_avx512`/`q80i_row_avx2` in `matvec_quant.cpp`. I pesi Q8_0
  sono già int8 con segno → niente nibble extract; si usa
  `madd_epi16` su una copia i16 dell'attivazione (`XQuant::q16`,
  generata in `quantize_x_q8_avx2`) — intero esatto, **nessuna
  saturazione** (la variante maddubs con offset +128 potrebbe
  overfloware i16, scartata). Dispatch `SERIUS_INTDOT=1` ora copre
  Q4_0/Q4_1/Q8_0/Q4_K (K%32==0). Corretto vs riferimento scalare
  (err = quantizzazione attivazione int8; AVX-512 e AVX2 identici).
  **Misura NON conclusiva**: soak 4h attivo durante il lavoro → numeri
  inutilizzabili; riverificare a sistema scarico. Nota: con
  `SERIUS_INTDOT=1` `MatvecQuantK.Q4KMatchesReference` fallisce per
  tolleranza (test tarato sul path fp) — tradeoff di precisione noto,
  non un bug.
- **AVX512-VNNI: la CPU CE L'HA (2026-11-24)** — CPUID leaf7.0:ECX
  bit11=1 su i9-11900H (la nota "mancanza di VNNI su Rocket Lake" era
  sbagliata: manca solo AVX-VNNI VEX, non AVX512-VNNI EVEX).
  `CpuInfo::has_avx512_vnni` aggiunto (dispatch.cpp cpuid). Kernel
  `q40vnni_row_avx512`/`q41vnni_row_avx512`/`q80vnni_row_avx512`:
  `vpdpbusd` fonde maddubs+madd in 1 istruzione; Q8_0 usa offset +128
  sui byte (sicuro: accumulo i32, niente saturazione i16). Con
  `SERIUS_INTDOT=1` il dispatch preferisce VNNI se supportato.
  Output VNNI identici al path non-VNNI (stessa attivazione int8).
  Q4_K VNNI non implementato.
- **Misura VNNI a sistema scarico (2026-11-24, i9-11900H, micro-bench
  `%TEMP%\mvq_bench`)**: VNNI **PERDE** ovunque — q41 4.3 vs 6.8 GB/s,
  q80 7.4 vs 14.8, q40 15.4 vs 15.3 (intdot non-VNNI). Dispatch corretto:
  kernel VNNI solo con `SERIUS_VNNI=1` esplicito. **Scoperta
  collaterale**: int-dot Q8_0 (madd_epi16) è **2.2x più veloce del path
  fp** (14.8 vs 6.7 GB/s) — unico tipo dove int-dot vince; Q4_0/Q4_1
  restano più veloci in fp (18.9/11.5 vs ~15/7 GB/s). Candidato:
  abilitare int-dot Q8_0 di default (stessa classe di precisione del
  Q8_1 di llama.cpp) dopo verifica end-to-end tok/s.
- **Verifica end-to-end int-dot (2026-11-26, i9-11900H, 64 token,
  output identici)**: Qwen2.5-0.5B Q4_K_M `--gpu cpu` = 2.69 tok/s
  baseline vs 2.77-2.87 con `SERIUS_INTDOT=1` (~parità, atteso: Q4_K
  attention non ha kernel int-dot e le FFN sono requantizzate Q6_K→Q4_1).
  SmolLM2-135M Q8_0 = baseline 17.2/13.7 tok/s vs INTDOT 17.9/21.1 —
  **range sovrapposti, nessun guadagno e2e misurabile**: il 2.2x del
  micro-bench Q8_0 non si traduce perché a 135M parametri la GEMV non
  domina (lm_head 49k vocab + attention + sampler). Lasciato opt-in;
  rivalutare solo se si misurerà un modello grande con GEMV >50% del
  tempo (profiling `[prof]` MLP share).
- **BUG LIMITE ARCHITETTURALE TROVATO (2026-11-26)**: `load_all_tensors`
  (`gguf_loader.cpp`) dequantizza OGNI tensore a FP32 in
  `core::Tensor` **anche quando produce anche un `QuantWeight` packed** —
  i due vengono entrambi conservati (`hf_llama_loader.cpp` copia il fp32
  nei buffer modello E popola le fused quant). Risultato: RAM =
  ~4 byte/parametro + packed, indipendente dal quant. Qwen2.5-7B Q8_0
  (8GB file) richiede ~38GB → segfault su 24GB RAM. Per testare modelli
  grandi serve o (a) saltare la copia fp32 per i tensori con QuantWeight
  (attenzione: il path prefill M>1 usa probabilmente i pesi fp32 —
  serve GEMM packed o dequant-on-the-fly), o (b) modelli ~3B che
  entrano nel budget (~12.4GB fp32 + ~3GB packed per 3B).
  **RISOLTO (2026-11-27, opzione a)**: `SERIUS_GGUF_PACKED_ONLY=1` salta
  la copia FP32 in `load_all_tensors` per i tensori 2D con QuantWeight
  (tranne token_embd/output.weight, serviti densi) e rilascia le copie
  FP32 del modello dopo il setup quant. Il path prefill dequantizza
  on-the-fly via `proj_dense` (fallback in `llama_inference.cpp`), decode
  usa `matvec_q` packed. Verifica: Qwen2.5-0.5B Q4_K_M logits
  **identici** baseline vs packed-only; **Qwen2.5-7B Q8_0 (8GB) ora
  carica e genera** (196 tensori rilasciati, ~143 tensori FP32 residui
  = embd/lm_head/norm). Safety net: il loader rifiuta il modello se una
  proiezione resta senza FP32 e senza QuantWeight valido.
  **Bug trovato e fixato in verifica (2026-11-27)**: modelli con
  token_embd/output.weight quantizzati (tutti-Q8_0 come Qwen2.5-3B/7B)
  producevano gibberish — `require_tensor` skippava anche le
  embeddings. Fix: stessa esenzione di `load_all_tensors`. Verificato:
  `dequantize_quant_weight_dense` **bit-exact** vs fp32; Qwen2.5-3B
  Q8_0 output **identico** baseline ("Paris. The country's official
  language is French, and the currency used there is the euro (EUR",
  conf 0.38046) e **più veloce** (18.5s vs 22.7s per 20 token —
  minore pressione RAM); **Qwen2.5-7B Q8_0 genera coerente** ("Paris,
  which has a population of", conf 0.53) a ~0.44 tok/s CPU.
- **Test 3B (2026-11-26, Qwen2.5-3B-Instruct Q8_0, 32 token, 26
  generati)**: ATTENZIONE — `matvec_quant.cpp` corrente abilita int-dot
  **di default sulle CPU AVX512-VNNI** (`vnni_ok`), quindi la baseline
  normale USA già il kernel VNNI. Misure: default/VNNI-intdot =
  1.568/1.578 tok/s; `SERIUS_NO_INTDOT=1` (fp) = 1.413 tok/s →
  **+11% e2e**, coerente col micro-bench (kernel VNNI q80 = 7.4 vs fp
  6.7 GB/s, solo +10%). La run "0.79 tok/s" era contesa (subito dopo
  il crash del 7B). `SERIUS_INTDOT=1 SERIUS_NO_VNNI=1`
  (kernel madd_epi16) = **1.32 tok/s — PIÙ LENTO del default VNNI**
  nonostante il micro-bench lo dia 2x: il ranking dei kernel in
  isolamento non si traduce e2e (GEMV non è l'unico costo e i pattern
  di accesso cambiano). Default VNNI-intdot attuale (+11% vs fp)
  corretto; non invertire.
- **Misure pulite a sistema scarico (2026-11-23 notte, prima del
  throttle termico)**: Qwen2.5-0.5B Q4_K_M `--gpu cpu` = **8.49 tok/s**
  AVX-512 default; `SERIUS_NO_AVX512=1` (AVX2) = 7.21; `SERIUS_INTDOT=1`
  = 8.25 (parità, non abilita). **Attenzione**: il laptop throttla in
  ~10 min di carico sostenuto — run consecutivi danno 5-6 tok/s;
  confrontare solo run ravvicinati o brief.
- **Profiling pulito (310 token)**: MLP=50.3ms/tok (gu=33.5, down=15.6),
  head=16.5ms/tok, attention=11.2ms/tok; fwd=82.5ms/tok + sampler
  ~11ms → ~10 tok/s con thread caldi.
- **Tentativo software-prefetch (2026-11-23, RISULTATO NEGATIVO)**:
  `prefetch_quant_weight` (dichiarato in blas.h ma MAI chiamato) ora
  invocato per i pesi del layer successivo nel decode loop
  (`llama_inference.cpp`, opt-in `SERIUS_PREFETCH=1`, default OFF).
  Misura: neutro/peggiore su i9-11900H — le ~190K prefetch/layer
  costano quanto il beneficio. Tenere il codice per ri-test su altri
  uarch; NON abilitare di default senza misura pulita.
- **Prossimo target CPU realistico**: ~6.3GB/s effective vs theoretical
  ~30GB/s; kernel fp32 Q4_K AVX-512 già buono. Il gap vs llama.cpp
  (~4-7x) è strutturale: serve un loop stile ggml (thread persistenti,
  kernel AVX2 ottimizzati alla loro maniera) — progetto a sé, non
  kernel-level tweak. lm_head (21%) e attention (13%) sono i secondi
  target dopo MLP (61%).
- **Ipotesi gap CPU**: kernel fp32-dequant ~0.44 instr/peso vs
  llama.cpp che usa maddubs int-dot (~4x più efficiente); servirebbe
  int-dot path per Q4_1/Q8_0 (quello attuale copre solo Q4_0/Q4_1 con
  attivazione Q8_1 e Q4_K non è coperto per niente) oppure kernel
  con dequant in int16 e moltiplicazione intera.
- **Da fare**: ~~estendere `SERIUS_INTDOT` a Q8_0~~ ✅ fatto 2026-11-24
  (mancano solo la misura a sistema scarico e l'eventuale VNNI);
  `q8_1` activation su Q4_1 già supportato — non default perché misurato
  parity (8.25 vs 8.49 tok/s); se lm_head >15% → logits
  solo su candidati top-k o lm_head nativo packed. Ultima misura
  era 0.23 tok/s (3.8s/token) MA con sessione parallela che lanciava test in
  loop — contesa CPU probabile, non necessariamente regressione.
- Comando: `SERIUS_PROF=1 ./build-ninja/src/serius.exe generate --model
  models/smollm2-q4/SmolLM2-135M-Instruct-Q4_0.gguf --gpu cpu --prompt Hi
  --max-tokens 32 --temperature 0`. Il profiler stampa breakdown ogni 300
  forward (`[prof]` su stderr).
- Se confermato ~17 tok/s: gap reale = kernel. `src/blas/matvec_quant.cpp`
  `pick_row_fn()`: Q4_0/Q4_1/Q8_0 hanno AVX-512; **Q4_K/Q5_K solo AVX2 o
  scalar** — Q4_K_M è il quant più diffuso, è il target.
- Implementare `q4k_row_avx512` (layout: superblock 256w/144B, 8 sub-blocchi
  32w, scale/min 6-bit packed — vedi `q4k_scale_min` e `q4k_row_scalar`).
- Anche valutare `SERIUS_INTDOT=1` (int8-dot path, attualmente opt-in,
  misurato parity su Q4_0/Q4_1 — riverificare su Q4_K dopo kernel AVX-512).
- Verifica: stesso comando generate, confrontare tok/s; output coerente;
  test di parità se esistenti per matvec_q.

### 2. Continuous batching nel server HTTP
- Oggi una request alla volta per modello (`src/server/server*.cpp`,
  tutto sotto `inference_mutex_`).
- Serve: sessioni KV multiple per modello (KVCache già istanziato per
  LoadedModel — serve un pool/slot per request), scheduler decode
  round-robin o chunked, SSE per-request isolato.
- Rischio: CUDA graph è legato a (model, cache) — cache multipli =
  graph ctx per slot o path eager per slot extra.
- Partenza: leggere `handle_chat_completions` in server.cpp e
  `KVCache`/`llama_forward_single_token` dispatch.
- **Scoping 2026-11-27 (Devin)**: `src/server/batcher.{h,cpp}` contiene
  già un `ContinuousBatcher` (slot + coda + `iteration(forward_batch)`)
  ma è **codice morto** — nessun caller. Il vero collo è a valle:
  serve un decode batched M×1 (oggi `llama_forward_single_token` è
  single-seq; il batched prefill esiste ma non adatto al decode con KV
  per-seq). Su GPU il CUDA graph è single-seq: o graph per slot
  (memoria ×N) o eager batched nuovo. Su CPU il decode è bandwidth-bound
  → batching aiuta poco (GEMV→GEMM migliora l'efficienza ma la
  bandwidth resta il tetto). **Raccomandazione onesta**: il payoff
  reale è su GPU con modelli che stanno in VRAM; stimare 2-4 sessioni
  di lavoro. Alternativa economica: pool di KV cache + N stream
  seriali (concurrent requests = context switch, non batching) che
  almeno toglie l'head-of-line blocking percepito.

#### Piano continuous batching — sottofasi (multi-sessione)

Vincoli noti: `infer::KVCache` è già per-sequenza (layers+k/v+current_len)
ma il server condivide UNA kv_cache per modello con prefix-reuse via
`cached_token_ids`; `llama_forward_single_token` è single-seq;
`sample_gpu_candidates` lavora su logits GPU; CUDA graph è single-seq
e embedde puntatori KV grezzi (graph_ctx distrutto su realloc KV);
`inference_mutex_` serializza tutto.

- **F1 — Decode batched primitive (CPU, correctness-first)** — **FATTO
  (2026-11-29, Devin)**: `llama_decode_batch(model, token_ids[M],
  positions[M], caches[M]) -> vector<Tensor>` in
  `llama_inference.{h,cpp}` — v1 loop su `llama_forward_single_token`
  per seq con KVCache proprio. Test `DecodeBatchMatchesSerial` in
  `test_llama_inference_cuda.cpp`: 3 seq × 4 step, logits
  **bit-identical** al seriale (PASS). Prossimo: F2 scheduler.
- **F2 — Scheduler + KV pool server-side** — **FATTO (2026-12-01,
  Devin)**: `src/server/gen_scheduler.{h,cpp}` — `LlamaGenScheduler`
  (un thread per modello, `--max-batch N`, default 1 = path legacy
  invariato). Prefill serializzato (`prefill_llama`), decode
  round-robin via `llama_decode_batch` con `KVCache` per slot.
  `ChatSseFormatter` estratto da `stream_llama` e condiviso
  (chunk SSE byte-identici). `GenSlot` = handle consumer
  (mutex+cv+code chunks); `gen_slot_result`/`gen_slot_stream`.
  Integrazione: `LoadedModel::scheduler` creato in
  `maybe_create_gen_scheduler` dopo l'offload; HTTP chat +
  completions (stream e non-stream, JSON retry inclusi) e WebSocket
  instradano via `llama_gen_submit` — submit sotto
  `inference_mutex_`, consume FUORI (unique_lock + unlock) per non
  serializzare le attese. UAF su JSON retry fixata (re-find modello).
  `sink.done` opzionale in `gen_slot_stream` (WS non lo setta).
  Verificato live: 4 req concorrenti ×40 tok in 1.74s (vs ~9s
  seriali), streaming SSE corretto, nessun errore in log.
  NOTA: `batcher.{h,cpp}` resta codice morto — candidato a rimozione.
  Prossimo: F3 misura CPU onesta, F4 decode batched GPU.
- **F3 — Misura CPU onesta** — **FATTO (2026-12-01, Devin)**.
  Misurato su SmolLM2-135M Q4_0 CPU, 8 req concorrenti ×100 tok,
  prompt IDENTICI (temperature 0):
  - `--max-batch 1` (seriale): 800 tok in **9.45s** → 84.6 tok/s
    aggregato; latenza per-request 1.2s → **9.1s** (head-of-line
    blocking: l'ultima request aspetta tutte le precedenti).
  - `--max-batch 8`: 800 tok in **13.65s** → 58.6 tok/s (**-31%**);
    tutte le request finiscono insieme a ~13.3s (fairness perfetta).
  **Conclusione**: su CPU il batching compra fairness ma perde
  throughput — la decode work è identica (decode_batch itera i
  single-forward) e si perde il prefix-cache condiviso (ogni slot
  prefilla da zero). Con prompt DISTINTI il gap si riduce (la
  prefill va pagata in entrambi i path). Decisione: `--max-batch`
  resta opt-in (default 1); se si vorrà batching CPU di default
  serve un KV pool con prefix-sharing tra slot (F5+). Il vero
  payoff resta F4 GPU.
- **F4 — Decode batched GPU** — **MISURATO (2026-12-02, Devin)**.
  Il "bug EOS" è RISOLTO come non-bug: divergenza numerica
  FP16(GPU)-vs-FP32(CPU) su argmax di coltello (margine 0.12 <
  rumore RMS ~0.12 sui 49k logits). Tutti i path GPU
  (batched prefill, decode eager, CUDA graph) coerenti tra
  loro; la CLI "funzionava" solo grazie a repeat_penalty 1.15
  di default. Diagnosi completa in nota sotto / subagent.
  **Misura GPU (SmolLM2-135M Q4_0, 4 req ×60 tok, prompt
  identici, temp 0)**:
  - `--max-batch 1` (graph decode + prefix cache): 240 tok in
    **0.69s** → ~350 tok/s aggregato; per-request 0.22-0.43s.
  - `--max-batch 4` (decode_batch → eager per-slot): 240 tok in
    **3.25s** → ~74 tok/s (**~5x più lento**): l'eager decode
    rinuncia ai CUDA graph (~4x) E ogni slot prefilla da zero
    (niente prefix cache condivisa).
  **Conclusione onesta**: `llama_decode_batch` GPU eager è un
  path di CORRETTEZZA (4/4 output identici e validi), non di
  performance. Il payoff reale richiede kernel M×1 batched
  (amortizzare la lettura dei pesi su M sequenze — come fa
  llama.cpp continuous batching) oppure graph-per-slot
  (throughput uguale al seriale, solo fairness migliore).
  TODO: (a) kernel batched M×1 per le proj quantized +
  attention su KV multiple — **FATTO (2026-12-05)**:
  - `gemv_quant_vec_h_batch<M>` in `fused_kernels.cu` (kind 3-7,
    M=2..8): i pesi quantizzati vengono letti UNA volta e applicati
    a tutte le righe attivazione; stessa mappatura lane del kernel
    single-seq.
  - Kernel di supporto batch: `rope_bias_rows` (bias+RoPE+scale su
    righe strided del blocco qkv), `kv_write_batch_f16` (K+V write
    multi-cache con v_bias fuso), `gqa_decode_attention_f16_batch`
    (una launch per M sequenze, cache KV per-slot), `swiglu_rows`.
  - `llama_decode_batch_fused` in `llama_inference_cuda.cpp`:
    orchestrazione M×1 completa (embed gather, per-layer
    rmsnorm→qkv→rope→kv→attn→o→mlp, final norm, logits GEMV/BF16
    cublas). Dispatch automatico in `llama_decode_batch` per modelli
    full-offload idonei; qualunque layout non supportato (partial
    offload, dtype != FP16, hook interpretabilità, pos > 4096,
    pesi non quantizzati) ricade nel path eager per-slot.
    Kill-switch: `SERIUS_NO_BATCH_GEMV=1`.
  - Verifica: test `DecodeBatchFusedRealGGUFTest.FusedMatchesSerialOnGPU`
    (q4_k_m 0.5B, 3 seq × 3 step) — max_diff ~0.02 sui logits,
    argmax identici. Misura serve --max-batch 8, 8 req concorrenti:
    150 tok/dominio → 4.92s eager vs 3.24s fused (**~1.5x**);
    con 40 tok 2.83s vs 2.00s.
  (b) **FATTO (2026-12-05, decisione: warn, non disable)** —
  `Server::maybe_create_gen_scheduler` emette `spdlog::warn`
  esplicito quando `max_batch>1` e il modello risiede su GPU
  (embed_tokens su device GPU → copre full offload e partial
  offload, entrambi eager nel batch path); messaggio cita il
  ~5x slowdown misurato e suggerisce `--max-batch 1`.
  Decisione: il scheduler resta attivo perché compra fairness
  di latenza tra richieste concorrenti anche se costa
  throughput — disabilitarlo di default romperebbe chi ci fa
  affidamento per la concorrenza. CAVEAT documentato in
  `--max-batch --help` e `docs/cli-reference.md`.
- **F5 — Hardening** — **FATTO (2026-12-05)**:
  - `InferenceMetrics` (`metrics.{h,cpp}`): aggiunti gauge atomici lock-free `llm_scheduler_running_slots`, `llm_scheduler_waiting_slots` e contatori `llm_requests_cancelled_total`, `llm_requests_timed_out_total`, `llm_requests_rejected_total`, più `on_token_generated` ora chiamato in `LlamaGenScheduler::accept_token`. Esposti sia in Prometheus text sia in `GET /metrics` JSON.
  - `LlamaGenScheduler` (`gen_scheduler.{h,cpp}`): timeout per-slot (`--slot-timeout` / `GenParams::timeout_ms` / `"timeout_ms"` JSON), check cancellazione/scadenza pre-admit (salta `prefill_llama`), guard `max_new_tokens == 0`, double-finish guard, `gen_slot_result(..., timeout_ms)`.
  - `server.cpp`: `llama_gen_submit` restituisce `GenSubmitResult` → HTTP `503 queue_full` (senza leak di `active_requests_`) e HTTP `504 timeout`; aggiunti flag CLI `--max-waiting` e `--slot-timeout`.
  - Fix bug silenzioso `nlohmann::json::insert(begin(), {{"role","system"},...})` in `server.cpp` (RAG chat injection) e `server_generation.cpp` (`response_format` ChatML): chiamava l'overload range `initializer_list` inserendo 2 array invece di 1 oggetto `system`.
  - Test HTTP in `tests/test_server.cpp`: `BatchSchedulerMetricsAndZeroMaxTokens`, `BatchSchedulerQueueFullCancelAndTimeout`, `RagUnavailableWhenDisabled`, `RagCrudAndQuery`, `RagChatCompletionInjection` (17/17 `ServerTest`, `ctest` 759/759 verde).
  - Documentazione aggiornata: `docs/cli-reference.md`, `docs/api-reference.md`, `docs/experimental.md`.
  - Residuo opzionale: soak test prolungato con `--max-batch > 1` su carico concorrente reale.

Stima: F1 = 1 sessione, F2 = 1-2, F3 = 0.5, F4 = 1-2, F5 = 0.5-1.
Completare F1+F2 dà un server concorrente funzionante (context-switch
decode) anche se il batching GPU arriva dopo.

### 3. Prefill GPU batched (gap 0.3x)
- Batched prefill esiste (`SERIUS_PREFILL_BATCH` ON) ma usa pesi densi
  FP16/cublas path; llama.cpp usa GEMM quantizzato tiling.
- **Fatto (2026-11-23 notte)**: `quant_prefill_gemm` dequantizzava +
  traspondeva OGNI peso packed a OGNI prefill. Aggiunta cache FP16
  dequantizzata persistente (`prefill_dq_cache` in
  `llama_inference_cuda.cpp`, fingerprint dims/type/byte-samples,
  lazy alloc, fallback su OOM). Misura serve ~600 tok prompt + 8 out:
  **0.61s cold → 0.26-0.39s warm** (~2x). Beneficio solo con ≥2
  prefill per processo (server/chat multi-turn/bench) — `generate`
  one-shot non ne trae vantaggio. Prossimo: estendere a terza+ run
  e misurare tok/s prefill pura; valutare se conviene cache FP16
  completa all'offload per modelli che ci stanno in VRAM.
- Opzioni residue: GEMM packed diretto (kernel tiling tipo ggml),
  o dequant peak-memory più basso. Misurare con `serius bench
  --latency-only`.
- **Fatto (2026-12-06)**: `prefill_llama` nel server decodificava il
  prompt UN TOKEN ALLA VOLTA (`llama_forward_single_token`, commento
  "batched prefill disabled") → ~6s per prompt da 1.7k token su 0.5B
  Q4_K_M. Ora usa `llama_forward_inference_last` (batched CUDA) quando
  conviene: sempre per prompt freschi, e per suffissi grandi
  (`suffix*8 > len`) ricalcolando il prefisso — i path batched
  assumono pos=0 e non attendo al KV esistente, quindi il suffix
  mid-sequence resta per-token. Misura reale (Qwen2.5-0.5B Q4_K_M,
  GPU, prompt 911 tok, greedy): **5.43s → 2.57s wall (~2.1x)**,
  output identico al path per-token (`SERIUS_PREFILL_BATCH=0` come
  riferimento). Multi-turn con prefisso condiviso grande invariato.
- **Fatto (2026-12-06, Devin)** — **chunked prefill vero + prefix
  reuse E2E**:
  - Kernel `fused_masked_softmax_kvoffset` (softmax con bound causale
    `q_idx + pos_begin + 1`) in `fused_kernels.cu`; `llama_forward_cuda_impl`
    accetta `pos_begin` (RoPE offset, KV write a `current_len`, attention
    su KV esistente via `kv_buf`/`kT_full`/`v_full` + `repeat_kv`);
    `llama_forward_cuda_continue_last` chunka in `SERIUS_CHUNKED_MAX`
    (default 1024); API pubblica `llama_forward_inference_last_at_pos`.
  - `prefill_llama`: suffissi ≥32 con prefisso → chunked continuation;
    fallback per-token / re-prefill batched secondo convenienza.
  - **Prefix cache nello scheduler** (`gen_scheduler`): a `finish_slot`
    il KVCache della slot viene "donato" a `prefix_entries_` (move
    zero-copy, cap 8 entry / 1GiB, `SERIUS_PREFIX_CACHE=0` disabilita);
    a `admit_one` la entry con longest-common-prefix ≥32 token viene
    mossa nello slot e `prefill_llama` riceve `kv_ids` → solo il suffisso
    viene prefiltato. `Slot::seq_ids` traccia prompt+token feedati
    (invariante `current_len == seq_ids.size()` verificata a store).
  - Verifiche: test `ChunkedPrefillRealGGUFTest` (multi-chunk 384+1024+176,
    logits max_diff 0.022, argmax identici, decode-step diff 0.02);
    E2E `serve --max-batch 4` con storico conversazionale condiviso:
    `[sched] prefix reuse: 347 tokens`, r2 0.13s vs r1 0.34s, output
    corretti ("6.", "8."). `ctest -R "Server|Scheduler|E2E"` 41/41.
  - Corollario: `--max-batch>1` ora ha un vantaggio in più (slot attivi
    con prompt simili). Residuo: prefix cache nel path non-scheduler
    (`generate_llama` ha già `kv_ids` ma nessun store cross-request).
- **Fatto (2026-12-06, Devin) — WS-A.2 partial-offload continuation**:
  `llama_forward_partial_continue_last` in `llama_inference.cpp`:
  chunked GPU-prefix (`llama_forward_cuda_prefix_batched` via
  `llama_forward_cuda_impl` con `pos_begin` da `current_len`, layer
  range [0,ngpu)) + CPU suffix batched con `pos_offset=pos_begin`
  (`llama_attention_layer_cpu`/`compute_head_attention` supportavano
  già npos=pos_offset+qi+1 su KV esistente — nessun kernel nuovo).
  Check pesi suffix estratto in `partial_suffix_batched_ready`.
  Dispatcher `llama_forward_prefill_continue_last` ora copre anche
  partial offload. Verifica E2E (3B Q8_0, --gpu-layers 8, storico
  condiviso): prefix reuse 307 tok, suffisso ~43 tok prefiltato
  batchato (r2 32s vs r1 56s — se fosse andato per-token sarebbero
  serviti ~56s di suffix), output corretti. `ctest` 46/46.
- **Fatto (2026-12-06, Devin) — CPU continuation prefill**:
  `llama_forward_cpu_continue_last` in `llama_inference.cpp` — modelli
  CPU puri ora hanno suffisso batched con `pos_offset=pos_begin`
  (stessa semantica attention-su-KV del chunked CUDA; guardie: KV
  fresco, pipeline parallel, layer count incoerente → fallback
  per-token). Partial offload escluso di proposito (KV GPU non
  leggibile da CPU). Verifica E2E SmolLM2-135M `--gpu cpu
  --max-batch 2`: `[sched] prefix reuse: 43 tokens`, output
  corretti. `ctest -R "LLaMAInference|Server|Scheduler|E2E"` 50/50.
- **Fatto (2026-12-06, misure 2.3 — warm prefill / cache FP16
  completa)**: RTX 3060 Laptop 6GB, prompt ~420 tok ChatML,
  `max_tokens=1`, prompt distinti per evitare prefix reuse.
  - Qwen2.5-0.5B Q4_K_M: **cold 4.5-4.7k tok/s** (bench TTFT 85ms/401
    tok; prompt ~1.6k tok cold 337ms) → **warm ~9.2-9.4k tok/s**
    (~45ms/430 tok; ~1.6k tok warm 181ms → 9.2k). Stesso prompt su
    gguf **FP16 denso: 9.96k tok/s** (TTFT 40ms) → warm Q4_K_M ≈
    **94% del ceiling FP16**.
  - Qwen2.5-Coder-1.5B Q4_K_M: **cold ~1.0k tok/s** (416ms/421 tok)
    → **warm ~4.2k tok/s** (~97-109ms/430-460 tok). VRAM steady
    4.67GiB = packed ~1GiB + dq cache FP16 ~3GiB + KV → la cache
    lazy si popola per intero e sta in VRAM.
  - **Decisione: NO-GO** per "cache FP16 completa all'offload"
    eager al load. Il path warm è già il GEMM FP16 cuBLAS nudo al
    roofline della GPU; una cache eager sposterebbe solo il dequant
    one-time (~0.3s su 1.5B, ~40ms su 0.5B) dal primo request al
    load, a parità di picco VRAM, e perderebbe il fallback per-peso
    su OOM (`try/catch` → path per-call) che tiene il partial
    offload >VRAM. Il gap residuo di prefill vs llama.cpp è nel
    kernel GEMM (tiling/quant-packed), non nel dequant.

### 4. Partial offload performance — IN LAVORAZIONE (era: feature shipped rotta)
- **2026-11-29 — modelli >VRAM (Q8_0) debuggati end-to-end**:
  - **Bug RAM**: 7B Q8_0 (7.5GB) crashava/subiva paging — commit charge
    ~63GB su 24GB RAM. Cause: (a) ctor LLaMAModel alloca ~30GB FP32 densi
    poi packed_only li rilascia ma l'heap CRT tratteneva il commit;
    (b) `take_quant` copiava QuantWeight da qmap (~7GB dup); (c)
    `dev_bytes` host restava dopo upload (~4GB); (d) packed bytes dei
    layer GPU rimanevano in host (~8GB). Fix: CpuBackend usa
    VirtualAlloc ≥64MB (free → VirtualFree, commit restituito);
    take_quant fa move da qmap; dev_bytes rilasciato post-upload;
    bytes packed dei layer GPU-clear liberati; `quant_weight_bytes`
    ora usa `dev_stride*out`; `quant_prefill_ready_range` non richiede
    più `valid()` (bytes host vuoti OK).
  - **Bug velocità**: `llama_forward_suffix_cpu_batched` usa
    `proj_dense` che dequantizza+traspone OGNI peso packed a OGNI call —
    con packed_only (no dense FP32) il batched suffix costava ~10GB di
    dequant per prefill → 150s per 12 token su 3B. Fix: se un suffix
    layer non ha pesi densi, `llama_forward_partial_prefill_last`
    ritorna vuoto → fallback per-token con `matvec_q` packed.
  - **Misure**: 3B Q8_0 `--gpu-layers 12` → **0.87 tok/s** (era 0.08,
    ~11x); 7B Q8_0 `--gpu-layers 16` → **0.68 tok/s** (era 0.057, ~12x),
    output corretto. Private mem post-load: 7B = 44GB (era 63GB), 3B =
    21GB — ancora sopra i 24GB RAM → paging residuo.
  - **Fix grad tensors (2026-11-24, Devin)**: `make_param` in
    `llama_model.cpp`/`qwen_model.cpp` creava ogni param con
    `requires_grad=true` → `Node` ctor alloca `grad` a parità di
    dimensione (**doppio RAM per tutti i pesi**). Ora
    `requires_grad=false` (modelli inference-only, mai addestrati via
    autograd). Risultato: model-constructed 7B 46→28.7GB, 3B 25.6→13GB;
    **post-offload private: 7B = 15.5GB (era 44GB — sotto i 24GB!),
    3B = 8.3GB**. Decode 7B: 0.68→0.70 tok/s (paginazione eliminata,
    stabile). Picco transitorio durante load ancora ~46GB — monitorare.
    Residuo possibile: `values`/`tensors` heap in gguf_loader,
    `lm_head_t` transpose copy, KV cache.
  - `SERIUS_MEMPROF=1` stampa private/WS dopo il load (in llama_loader).
  - **packed_only è ora automatico** (`gguf_packed_only_for`: stima
    ~4B/param FP32 vs 40% RAM) — non serve più `SERIUS_GGUF_PACKED_ONLY=1`
    per modelli grandi; la env resta come override.
  - **Conferma indipendente (2026-11-29, build-ninja)**: 7B Q8_0
    `--gpu-layers 16` + packed_only, prompt "Once upon a time", 24 tok:
    **0.78 tok/s** vs CPU-only **0.54 tok/s** → +45%; output coerente.
    Layer sweep: 10→~0.3, 16→0.78, 22→0.15 (pressione VRAM degrada —
    optimum ~16-18 su RTX 3060 6GB). I segfault visti in sessione
    precedente erano ambientali (zombie 10.8GB + benchmark paralleli),
    non bug del path.
- `src/infer/llama_gpu_offload.cpp` + suffix CPU in `llama_inference.cpp`.
- **Baseline 2026-11-23**: ~0.3-0.6 tok/s — più lento del CPU pieno.
- **Dopo fix scratch (2026-11-24)**: `DecodeScratch` persistente in
  `llama_forward_single_token_cuda_impl` (niente più Tensor-ctor memset +
  cudaMalloc/cudaFree per layer/token; attention via copy_layout in buffer
  preallocati come il prefill). Misurato:
  - Qwen2.5-0.5B Q4_K_M `--gpu-layers 8`: 1.16 → **5.42 tok/s**
  - Qwen2.5-0.5B `--gpu-layers 23`: 4.58 → **13.66 tok/s** (batte il CPU
    pieno ~8.5)
  - Qwen2.5-Coder-1.5B `--gpu-layers 8`: 0.59 → **1.27 tok/s**
  - Qwen2.5-Coder-1.5B `--gpu-layers 16`: **1.95 tok/s**
- I pesi packed-quant nel prefisso erano già caricati dall'offload
  (`packed-quant` nel log) — il collo era solo alloc churn +
  transpose/contiguous per layer.
- **WS-A.4 CUDA graph per il prefisso parziale — IMPLEMENTATO
  (2026-12-02)**: `issue_decode_graph` ora accetta `n_gpu` (0 = full
  model, >0 = prefisso parziale): loop limitato a `[0,n_gpu)`, epilogo
  che folds l'ultimo down-delta e fa D2H del residual FP32 in un buffer
  pinned (`cudaHostAlloc`). Nuovo
  `llama_forward_single_token_cuda_prefix_graph` in
  `llama_inference_cuda.cpp` (stessa eligibility del full graph: FP16,
  embed GPU, 4 fused quant packed per layer prefix, GPU KV nel range;
  KV growth → re-capture; `SERIUS_NO_GRAPH=1` disabilita). Chiamato da
  `llama_forward_single_token_partial` con fallback eager.
  **Misura A/B stesso binario** (7B Q8_0, `--gpu-layers 16`, prompt
  "Once upon a time", 24 tok): graph **1.32 tok/s** vs eager
  (`SERIUS_NO_GRAPH=1`) **0.92 tok/s** → **+43%**; vs CPU-only 0.54 →
  **+144%**. Output identico, `[cuda-graph] prefix captured` conferma
  l'engagement. A 16 layer la stima VRAM (~6.4GiB) supera i 5GiB liberi
  — funzionante ma sul bordo; `--gpu-layers auto` (plan_partial)
  preferibile.
- Resta da fare: misura modelli >VRAM con grafico (WS-A.2 prefill
  batched prefisso FATTO 2026-12-06, vedi sezione 3).
- **2026-12-06 — misure >VRAM auto-offload (RTX 3060 6GB, 24GB RAM,
  `--gpu-layers auto`)**: Qwen2.5-7B Q8_0 (8GB) → **7/28 layer GPU**
  (auto-fit più conservativo del manuale 16 di nov: KV+graph scratch
  occupano VRAM). Decode warm **~0.44 tok/s** (40 tok in ~90s al netto
  del prefill), prefill ~26 tok in ~2.5s. **Cold-start**: la prima
  request dopo il load costa ~118s — page-fault warm-up dei ~6GB di
  pesi CPU (RSS cresce a ~11.6GB); le successive sono normali.
  **Picco transitorio di load misurato**: commit charge **58.7GB**
  (peggio del ~46GB stimato — il pagefile cresce e alza il limite),
  RAM fisica saturata **23.77/23.8GB**; steady-state post-load
  RSS ~11.6GB, commit ~34GB → ~10GB living in pagefile → paging
  residuo che contribuisce alla lentezza decode. La saturazione
  fisica è il motivo per cui il processo agente muore per primo.
  Residuo: identificare il buffer transitorio da ~30GB nel loader
  (candidati: staging tensors→packed, lm_head transpose, KV init).
  **RISOLTO (2026-12-06, Devin)**: il picco NON è nel loader GGUF ma
  nella costruzione del modello — `gguf_candidate` in `llama_loader.cpp`
  era popolato solo dentro i blocchi fallback tokenizer/config: con
  `tokenizer.json`+`config.json` presenti accanto al `.gguf`,
  `defer_dense_params=false` → ~4 B/param di proiezioni FP32 dense
  allocateggiate (~30GB su 7B) e rilasciate solo da
  `release_if_quant` a fine load. Fix: ricerca `.gguf` ora
  incondizionata. `SERIUS_MEMPROF=1` ora traccia anche picco per-tensore
  in `load_all_tensors` (`[memprof-peak]`) e stage in hf_llama_loader +
  KV init.
  **Follow-up (2026-12-06, Devin) — 4 ottimizzazioni implementate**:
  1. `load_all_tensors`: `values` FP32 lazy — in packed-only il dequant
     dei quantized 2D con `will_pack` è saltato del tutto (niente
     ~4 B/param transient né passata CPU); il tensor denso copia solo
     quando serve (embd/output/requant-dtypes).
  2. `lm_head_t` (~vocab×hidden FP32, ~2.2GB su Qwen2.5-7B) liberato
     dopo aver ottenuto `lm_head_q`: seq_len==1 usa il packed head,
     seq_len>1 ricade sul matmul di `lm_head` (resta denso),
     `logit_lens_head` ricostruisce la trasposta on-demand.
  3. KV cache: k/v FP32 non più allocati di default — solo se
     `SERIUS_KV_FP32=1` (stesso env che forza il path non-fp16);
     `update_kv_cache`/`ensure_kv_capacity` saltano le scritture FP32.
     Risparmio ~0.5-1GB su 7B; la stima `kv_cache_bytes` si adatta.
  4. `q_w/k_w/v_w/gate_w/up_w` packed bytes svuotati dopo
     `fuse_rows`/`fuse_rows2` riuscita (con check dimensioni): ~4GB
     su 7B. `release_if_quant`/`missing_weight` ora considerano il
     peso fused come coverage; il fallback `proj_dense` resta sicuro
     perché gli unfused vengono tenuti quando la fusion fallisce.
  Build + test_kv_cache_logic/test_llama_model/test_quant/
  test_prefix_cache/test_interpret verdi. Da rimisurare con
  `SERIUS_MEMPROF=1` sul 7B GGUF.
- **2026-11-24 (Devin)**: prefisso packed-quant upgrade —
  `offload_llama_model_partial` ora carica i `QuantWeight` fused
  (Q4_0/Q4_1/Q8_0/Q4_K- aligned) dei layer GPU + **lm_head packed**,
  saltando le copie dense FP16 → molto più layer in VRAM.
  **Batched partial prefill**: `llama_forward_cuda_impl` accetta un
  range di layer + output hidden `{seq,hidden}` FP32; suffix CPU
  batched (`llama_forward_suffix_cpu_batched`, dense FP32, solo
  logits dell'ultima riga). Fallback per-token su KV non-fresh o
  pesi non supportati. **GPU lm_head**: `llama_logits_gpu_last`
  (tiled dequant + cuBLAS) usato da entrambe le suffix → il logits
  GEMV CPU (~50 ms su vocab 152k) sparisce.
  Misure Qwen2.5-Coder-1.5B Q4_K_M (prompt 31 tok, 32 out, temp 0,
  output identico al full offload, conf ~0.432):
  - `--gpu-layers 24`: 0.8 → **19.6 tok/s**
  - `--gpu-layers 26`: **27.0 tok/s**
  - `--gpu-layers 27`: **37.0 tok/s** (fwd 21.8 ms/token)
  - `--gpu-layers 28` → full offload: 103 tok/s (il modello ci sta:
    ~1.94 GiB — la stima VRAM vecchia era obsoleta)
  Partial resta il path per modelli >VRAM; su questo HW il target
  sensato è metamà layers. Prossimo: misurare un modello che NON
  entra in VRAM (serve download 7B) e valutare graph per il prefisso.
- **2026-12-01 (Devin) — WS-A chiuso**: prefisso CUDA graph
  (`llama_forward_single_token_cuda_prefix_graph`, layer range
  `[0,n_gpu)` + D2H hidden su pinned buffer, log
  `[cuda-graph] prefix captured`) con fallback eager
  (`SERIUS_NO_GRAPH=1`, hook attivi, dtype/non-packed → log motivo
  una tantum). `offload_llama_model_partial` ristrutturato in 2
  fasi exception-safe: upload packed PRIMA di ogni mutazione
  (rollback di `gpu_data` su cudaMalloc fail → CPU fallback
  valido), check anticipo layer senza pesi GPU-packed né densi
  (packed_only + repack fallito), poi cast FP16. Misure RTX 3060
  6GB: SmolLM2-135M Q4_0 `--gpu-layers 10` → **40 tok/s** (CPU ~20);
  Qwen2.5-Coder-1.5B Q4_K_M `--gpu-layers 16` → **14.5 tok/s**;
  Qwen2.5-7B Q8_0 `--gpu-layers 20` → 1.25 tok/s vs 0.62 CPU-only
  (suffix CPU dominate; `--gpu-layers 27` → 0.28 tok/s per
  oversubscription WDDM, warning VRAM corretto). Target WS-A
  (decode ibrido ≥ CPU) raggiunto.

### 4b. Decode GPU eager (Senza graph): copertura e gap — FATTO
- Misurato 2026-11-23: `SERIUS_NO_GRAPH=1` sul Qwen2.5-0.5B Q4_K_M =
  **~158 tok/s** vs ~340-470 con graph e ~294-362 llama.cpp eager.
  Il CUDA graph vale ~2-3x: e' il vero vantaggio competitivo attuale.
- **2026-12-05 (Devin) — graph su modelli densi FP16 + layout misti
  IMPLEMENTATO**: `issue_decode_graph` non ha più una modalità globale
  (`ctx.dense` rimosso): ogni gruppo di proiezioni per layer — qkv,
  o, gate|up, down — sceglie **indipendentemente** tra GEMV packed
  (`gemv_quant_vec_*`) e GEMV denso split-K (`gemv_kn_sk_f16` +
  `convert_dtype`), perché i GGUF possono lasciare gruppi unpacked
  ( fuse_rows fallito ) accanto a gruppi packed. lm_head: kernel nuovo
  `logits_gemv_f16`, fallback `logits_gemv_f32`, oppure lm_head
  quantizzato (`lm_head_q`, requant Q4_0 della testa densa — l'offload
  salta le copie FP16/FP32). Eligibility via `graph_layer_eligible`
  (per gruppo: packed-con-dimensioni OR 3 tensori densi FP16 [K,N] su
  GPU) in full e prefix graph; `hidden<=4096` per le teste dense.
- **Copertura quant type verificata su modelli reali** (nessun
  "ineligible", decode graffiato): Q4_K_M (255 tok/s), FP16 denso
  (146 tok/s vs 111 eager), SmolLM2 Q4_0 (353) e Q8_0 (272),
  IQ4_NL requantizzato (136), Q2_K requantizzato (106). I tipi non
  supportati dal packer vengono requantizzati dal loader, quindi il
  graph vede solo kind 3-7 — tutti coperti dai kernel.
- Verificato: `DenseFp16GraphRealGGUFTest.GraphMatchesEagerOnGPU`
  (max_diff ≤0.035, argmax identici); `test_llama_inference_cuda`
  12/12 verdi.
- **Partial offload**: dal 2026-12-01 il prefisso GPU `[0,n_gpu)` ha
  il suo CUDA graph (`llama_forward_single_token_cuda_prefix_graph`)
  — vedi sezione 4; il suffix CPU resta eager per costruzione.
- Lavoro residuo: (c) ~~log esplicito del motivo~~ FATTO
  (`log_graph_ineligible_once`, una riga per (model,cache) con la
  causa). Nessun gap di copertura noto.

### 5. Packaging + release
- Installer Windows (es. WiX/NSIS o zip + script), bundlingCUDA runtime
  o requisito documentato, `docs/installation.md` aggiornato, versione
  in CMake (`--version` oggi 0.0), changelog.
- Igiene: `.gitignore` per *.obj/*.exe/*.log; verificare che `experimental/`
  non finisca nei package.

### 6. Stabilità
- **Soak test 4h SUPERATO (2026-11-27)**: `SeriusSoakNightly` ha
  completato 14400s con SmolLM2-135M Q4_0 su GPU, 4 utenti:
  **133.177 request, 0 errori, 8.3M token, ~570 tok/s aggregati
  stabili**, p50 328ms / p99 584ms, VRAM drift 0. RAM "LEAK" era un
  **falso positivo** del report (drift endpoint -2.1GB = memoria
  startup rilasciata, non leak) — fixato in `stress/report.cpp`
  (mediana run vs mediana coda, soglia +256MB).
- `ctest -j8` flaky: timeout o serializzazione test pesanti (individuare
  quali — probabilmente test CUDA/inferenza).
- Rebind listener già fixato (server.cpp run()); verificare con churn.

### 7. Parità API OpenAI residua
- `GET /v1/models/{id}` esiste — fare test HTTP live e marcare todo.
- **Fatto (2026-11-27, Devin)**: `stop` (string|array, con holdback
  corretto anche in streaming), `n>1` → 400 esplicito,
  `stream_options.include_usage` → chunk usage finale. In
  `generate_llama`/`stream_llama` + entrambi gli endpoint
  (`/v1/chat/completions`, `/v1/completions`).
- **Verificato live (2026-11-28)**: `n:2`→400 `invalid_request_error`;
  `stop:["5","10"]` su chat → output troncato, `finish_reason:stop`;
  streaming `stop:["7"]` → nessun "7" nei delta, chunk finale
  `usage` con `choices:[]` (formato OpenAI esatto); `stop` stringa
  su `/v1/completions` accettato.
- **Fatto (2026-11-29, Devin)**: `frequency_penalty`/`presence_penalty`
  (range [-2,2] validato → 400; applicati ai logits ultima riga in
  `apply_openai_penalties`, conteggi prompt+generated; se attivi il path
  GPU-candidates viene bypassato perché i penalty servono i logits CPU).
  Verificato live: output cambia con penalty=2.0, stream+penalty ok.
- **Fatto (2026-11-29, Devin)**: `logprobs`/`top_logprobs` (0-20,
  richiede logprobs:true → 400 altrimenti). Chat: `choices[].logprobs.
  content[]` {token,bytes,logprob,top_logprobs}; streaming: stesso
  formato per chunk, allineato ai token emessi (coda su byte-prefix di
  pending, trim su stop-sequence). Completions: shape legacy
  {tokens,token_logprobs,top_logprobs,text_offset}. Logprob = softmax
  temp-scaled full-vocab (top_k/top_p truncation non riflessa —
  approssimazione documentata). Verificato live su entrambi gli endpoint
  e in streaming.
- **Fatto (2026-11-29, Devin)**: `response_format` — `json_object` e
  `json_schema` come hint (system message inject per ChatML, suffisso per
  completions) + validazione output (fence ```json strip, object richiesto
  per json_object) + **un retry** con suffix correttivo sul path
  non-stream llama (KV prefix cache lo rende economico). `type:"text"` =
  no-op; type ignoto → 400. `json_schema` è **best-effort**: niente
  grammar/constrained decoding — la compliance dipende dal modello
  (verificato: SmolLM2-135M ignora l'hint; servono modelli più forti).
  Streaming: hint applicato, niente validazione/retry (chunk già inviati).
- **Fatto (2026-12-06, Devin)**: `user` accettato su chat+completions
  (stringa valida, altro tipo → 400 con `param:"user"`; ignorato a
  runtime — OpenAI lo usa solo per abuse monitoring). Errori
  riscritti con helper `openai_error_json` → shape completo
  `{message,type,param,code}` (param/code null se assenti) su tutti i
  400/404/503/504 dei due endpoint di generazione, SSE inclusi.
  Test `ServerTest.UserParamAndOpenAIErrorShape`.
- Ancora mancanti: se serve un vero `json_schema` vincolante serve un
  motore grammar (GBNF-style, grosso lavoro — stimato come continuous
  batching). NOTA: `stop`/`include_usage`/`penalties`/`logprobs`/
  `response_format` sono ignorati silenziosamente sui modelli
  `TransformerModel` (path didattico legacy).
- WebSocket non richiesto per ora.

### 8. Unificazione path inferenza
- `src/infer/` (produzione GGUF) vs `src/inference/` (autograd didattico).
- Decisione: marcare `src/inference/` come deprecated/experimental o
  migrare consumer. Non urgente per il prodotto ma riduce superficie.

## Profiling CPU decode — 2026-11-23

Setup: `SERIUS_NO_GPU=1 SERIUS_PROF=1 serius bench -m
models/smollm2-q4/SmolLM2-135M-Instruct-Q4_0.gguf -n 320 --latency-only`
(RTX 3060 laptop presente ma disabilitata; CPU = dotato AVX-512 del
laptop). Decode misurato: **25.5 tok/s** (30 tok: 29.0 tok/s — la
differenza e' warm-up/context growth).

Breakdown `SERIUS_PROF` (somma su 300 token, ms/token = /300):

| Componente | ms/tok | % di ~39ms/tok |
|---|---:|---:|
| MLP totale | 18.8 | ~48% |
|   - gate_up GEMV | 11.7 | ~30% |
|   - down GEMV | 6.4 | ~16% |
|   - mlp rest (silu/bias/add) | 6.6 | ~17%* |
| Attention totale | 10.5 | ~27% |
|   - pre (norm/qkv proj) | 5.0 | |
|   - head (attn+softmax+o) | 2.7 | |
|   - post | 2.8 | |
| lm_head GEMV | 5.3 | ~14% |

GEMV totali (qkv+o+gateup+down+lm): **~30ms/tok ≈ 77% del decode**.

Conseguenze:

1. Decode e' **bandwidth-bound sui kernel GEMV quantizzati** — coerente
   col ~6.3 GB/s misurato. Il gap vs llama.cpp non e' in un singolo
   kernel ma nella somma: piu' layer × piu' launch OMP × sync.
2. **lm_head e' ~14%** (vocab 49152 × hidden 576 = 28M pesi, ~21% dei
   parametri del modello). Candidato: per top-k/top-p/greedy si possono
   calcolare solo i logits necessari (chunked top-k o early-exit),
   oppure tenere lm_head in fp16 su CPU.
3. **mlp rest 6.6ms/tok** e' alto per elementwise — verificare se
   silu/bias/residual non sono fusi (gate_up e' gia' fused).
4. Attention ~27%: con seq corta (10-50 tok) e' overhead di
   kernel/launch, non FLOPs — candidati a fusione o kernel dedicato
   decode a 1 token.
5. **Prefill non e' il collo di bottiglia a questo scale**: prompt 47
   tok → TTFT 1325ms = **35.5 tok/s prefill > 28.8 decode** (batch GEMM
   batched e' piu' efficiente del GEMV decode). Il 13 tok/s della run
   precedente era warm-up/noise. Da riverificare a prompt molto piu'
   lunghi (attention O(n^2) inizia a contare oltre ~1k tok).

Prossimi step consigliati (in ordine d'impatto):
- ~~Misurare OMP threads~~ **FATTO**: sweep OMP_NUM_THREADS su i9-11900H
  (8C/16T): 6→23.3, **8→32.0**, 10→30.9, 16→~25 tok/s decode. I core
  fisici vincono — decode e' memory-bound e i sibling HT aggiungono solo
  overhead di barrier. Implementato `blas::physical_core_count()` +
  `configure_omp_threads()` (dispatch.cpp): default OMP = core fisici,
  `OMP_NUM_THREADS` esplicito vince. Chiamato in `main_cli`.
  Decode 24.8→~29 tok/s misurato (con contesa di fondo); ~32 a sistema
  scarico.
- AVX-512 vs AVX2 verificato: 24.8 vs 16.5 tok/s — AVX-512 resta
  preferibile anche su Rocket Lake (double-pumped ma win sui 512-bit
  accumulators).
- Sampler verificato gia' ok: top-k sui logits grezzi, solo k exp.
- Kernel GEMV Q4_0 AVX-512 gia' scritti bene (16 accumulator, prefetch,
  row2 pairing); restano candidati micro-ott: piega del termine -8*d*sx
  (correzione Q4_0) nel kernel — stimato ~10-15% kernel, rischio medio.
- Misurare prefill a prompt >1k tok (attention O(n^2)).

## Breakdown GEMV per tipo — misurato 2026-11-24 (SERIUS_PROF)

Setup: `SERIUS_NO_GPU=1 SERIUS_PROF=1 OMP_NUM_THREADS=8 serius generate
-m qwen2.5-0.5b-instruct-q4_k_m.gguf -n 300`. I valori `g_*` del report
sono somme su 300 token: divisi per 300 danno ms/tok. Decode ~8.1 tok/s,
fwd ~109.7 ms/tok.

| GEMV | tipo effettivo | ms/tok | % GEMV | byte/tok | GB/s |
|---|---|---:|---:|---:|---:|
| gate_up (fused) | Q4_1 | 48.3 | 46% | 130.7 MB | 2.71 |
| lm_head | Q4_0 | 24.2 | 23% | 76.6 MB | 3.17 |
| down | Q4_K(12 layer)+Q4_1(12) | 21.7 | 21% | ~62 MB | 2.86 |
| qkv (fused) | Q4_1 | 6.0 | 6% | 15.5 MB | 2.60 |
| o_proj | Q4_1 | 4.7 | 4% | 12.0 MB | 2.58 |
| **totale** | | **~105** | **96% di fwd** | ~297 MB | ~2.8 |

Nota: il GGUF "q4_k_m" e' un mix custom (prevalentemente Q5_0 + Q6_K/Q4_K
su down + Q8_0 su lm_head); il loader normalizza quasi tutto a Q4_1
(Q5_0/Q6_K non hanno kernel packed), Q4_K resta nativo dove in%256==0,
lm_head forzato a Q4_0. Quindi **Q4_1 e' il tipo che domina il decode**
(~74% dei byte), non Q4_K.

Conferme:
- time-share ~= byte-share → decode davvero bandwidth-bound.
- lm_head Q4_0 e' il kernel piu' efficiente/byte (3.17 GB/s): le 151936
  righe danno il miglior parallelismo OpenMP.
- GEMV = 96% del forward: norm/silu/residui/softmax insieme ~5 ms/tok.
- Priorita' kernel: gate_up (+10% = ~4.8 ms/tok) > lm_head (top-k
  early-exit o chunked) > down. Int-dot Q8_0 irrilevante su questo
  modello (nessun GEMV Q8_0 nel path dopo la fusion qkv).
- **Caveat micro-bench** (`%TEMP%\mvq_bench\bench.exe`): riusa lo STESSO
  QuantWeight per N iter → dopo la prima iter il peso e' in L3 e i GB/s
  misurati (8-20) sono bandwidth L3, non DRAM. Nel decode reale ~75-300
  MB/token streamano da DRAM → i ~2.8 GB/s in-model sono i numeri giusti.
  Per misure realistiche servirebbero piu' pesi o `MADV_DONTNEED`/flush
  tra iter; in ogni caso la proiezione "kernel isolate sono veloci"
  non si applica al decode.
- **Soak attivo**: `serius.exe` (PID ~13k, ~9.4GB) gira durante le misure
  → contende CPU E bandwidth DRAM. Riverificare a soak fermo prima di
  concludere su micro-ott kernel.
- **WIN — prefetch hint NTA (2026-11-24, misurato a sistema scarico)**:
  i kernel GEMV (`q40/q41/q80/q4k_row_avx512`) usavano
  `_mm_prefetch(..., _MM_HINT_T0)` → pesi in L1 ~16 blocchi prima dell'uso
  (migliaia di cicli): eviction prematura + thrash di L1 su x/KV/scores.
  Cambiato in `_MM_HINT_NTA` (4 siti in matvec_quant.cpp;
  `prefetch_quant_weight` resta T0 — la sua funzione e' scaldare cache ed
  e' opt-in). **Misura A/B stessa macchina, 300 tok, 2-3 run**:
  T0 = 26.9/28.7 tok/s (media ~27.8) → NTA = 51.1/44.6/43.7 (media ~46.5)
  = **+67% decode**. A/B su Qwen2.5-0.5B Q4_K_M (Q4_1-dominante,
  150 tok, sistema scarico): T0 = 14.7 → NTA = 19.0 tok/s = **+29%**.
  AVX2 kernel non hanno prefetch (nulla da cambiare). Attenzione:
numeri assumono sistema scarico — riverificare che il gain regga con
  carico (il NTA dovrebbe aiutare anche sotto contesa, ma non misurato).

## Sessione 2026-11-27 — audit F4.13-15, CUDA graph logging, ctest verde

- **Speculative decoding fixato** (`src/infer/speculative.cpp`):
  - F4.13: verifica target ora usa `p(·|seq, x̂_0..x̂_{i-1})` (prefix senza
    il token verificato) — prima si valutava la riga successiva e la
    acceptance ratio non era esatta.
  - F4.14: rimosso l'early-stop dopo rejection — `generate` produce i
    `max_tokens` richiesti (corrected token + nuovo round).
  - F4.15: `acceptance_rate = accepted/drafted_tokens` (nuovo campo
    `Metrics::drafted_tokens`); prima `accepted/draft_steps` sovrastimava.
  - Regression test `SpeculativeDecoder.ContinuesAfterRejection` — 3/3.
- **CUDA graph eligibility logging** (`llama_inference_cuda.cpp`):
  `log_graph_ineligible_once()` emette un warn per (model, cache) con il
  motivo (dtype, embed/lm_head GPU, proiezioni packed, ctx>4096, hook,
  capture fail) — prima il fallback eager era silenzioso.
- **`ctest -j8` completo: 490/491 PASS**, 7 skip (richiedono modelli
  reali), `test_cuda` "Not Run" = serve `ctest -C Release` col generator
  VS (non è un fallimento). `KVCacheTest.RollingBufferOverwrite` torna
  verde dopo i fix kv_cache.
- **Riverifica NTA a sistema scarico** (build `build/`, Release):
  SmolLM2-135M Q4_0 **~63–76 tok/s** decode CPU (era ~27.8 T0), 
  Qwen2.5-0.5B Q4_K_M **~16–19 tok/s** (era ~14.7 T0). `BENCHMARKS.md`
  aggiornato. Possibile contributo ulteriore dai kernel VNNI modificati
  in parallelo.
- **`server_generation.cpp`**: `free_graph` locale rimosso in favore di
  `core::autograd::free_graph` (in `autograd/engine.{h,cpp}`) — era
  ambiguo dopo l'aggiunta della versione condivisa.
- **`cmd_mcp.cpp`**: `serius_info` usa `SERIUS_VERSION` invece di
  hardcoded "0.1.0".
- Piano residuo completo: `todo/piano_residuo_2026-11-27.md`.
  Rimasti: continuous batching (3.1), soak stress (3.2), parita' OpenAI
  residua (3.3), installer/docs (4.1), partial offload/prefill gap
  (2.1/2.3 — lavoro utente), ggml-loop opzionale (1.3).

## Avvertenze operative

- **Windows exe lock**: `serius.exe` in esecuzione blocca il link
  (LNK1104). Prima di rebuild: `taskkill //F //IM serius.exe` o controllare
  `tasklist //FI "IMAGENAME eq serius.exe"`. Sessioni parallele di agenti
  possono spawnare test — riprovare il link se fallisce.
- **Contesa misure**: benchmark CPU/GPU vanno fatti a sistema scarico;
  altre sessioni agenti invalidano i numeri.
- **CUDA graph**: i puntatori K/V sono catturati nel graph — mai
  reallocare KV senza `graph_ctx_destroy`/ricapture. `KVCache::instance_id`
  è la guardia anti-stale.
- **Non committare**: working tree contiene modifiche miste di più agenti;
  il proprietario decide i commit.
- Build: `cmake --build build-ninja` (Ninja+MSVC, `SERIUS_USE_CUDA=ON`).
  Le sorgenti `experimental/` richiedono `-DSERIUS_EXPERIMENTAL_*=ON`.
- Test: `ctest --test-dir build-ninja --output-on-failure`.

## Metriche di successo per "vendibile"

- `--gpu-layers N` decode ≥ CPU-only sullo stesso modello — **RAGGIUNTO
  2026-12-01** (7B Q8_0: 1.25 vs 0.62 tok/s; 1.5B Q4_K_M: 14.5 tok/s;
  SmolLM2: 40 vs ~20 tok/s).
- Decode GPU eager ≥ 0.8x llama.cpp (oggi ~0.5x senza graph).
- CPU decode ≥ 0.7x llama.cpp stesso HW (stime 2026-11-27 a sistema
  scarico: SmolLM2 Q4_0 ~63–76 tok/s, Qwen2.5-0.5B Q4_K_M ~16–19 tok/s —
  ratio vs llama.cpp stesso HW non ancora misurato).
- Prefill ≥ 0.6x llama.cpp.
- Server regge ≥4 richieste concorrenti con batching (oggi 1).
- `serius serve` + installer funzionante su Windows pulito.
- Zero crash noti su soak 30min; test suite verde `ctest -j8`.
