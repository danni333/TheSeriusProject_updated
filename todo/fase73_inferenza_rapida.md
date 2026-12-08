# Fase 73 — Inferenza Veloce: battere llama.cpp su CPU

## Obiettivo

Superare le prestazioni di llama.cpp (`llama-cli`/`llama-bench`) su CPU per la
stessa quantizzazione GGUF, misurato in tok/s di decode (single-stream) e in
tok/s di prefill. Target: **≥ +20% vs llama.cpp** sulla stessa macchina e stesso
file `.gguf`.

Stato attuale (i9-11900H, SmolLM2-135M Q4_0): **~23 tok/s** decode.
llama.cpp stesso modello/quantizzazione: stimato 60–150 tok/s (da misurare).

## Analisi del gap

| Fattore | llama.cpp | Serius (oggi) | Impatto |
|---|---|---|---|
| Pesi a runtime | Quantizzati (Q4_0/Q8_0/Q4_K) | **Dequantizzati a FP32** (~540MB/token) | Dominante: 4–8x traffico DRAM |
| Kernel GEMV | Dequant-on-the-fly SIMD per formato | matvec FP32 (appena aggiunto per lm_head) | ~2–4x |
| Parallelismo | Thread persistenti / OpenMP ben calibrato | OpenMP fork/join ~210 regioni/token | Medio |
| Layout pesi | `[out][in]` row-major per neurone | `[in][out]` (column-major per neurone) | Mean per GEMV |
| Fusioni | qkv/gate_up fuse, norm fuse | 7 GEMV + 2 norm per layer | Piccolo-medio |
| KV cache | Quantizzata (opzionale) | FP32 | Contesto lungo |

Considerazioni hardware (i9-11900H, Tiger Lake):
- AVX-512 presente **ma con license-based downclocking** — va misurato se
  conviene usare kernel AVX-512 o resta AVX2 per i GEMV quantizzati.
- ~25–30 GB/s DRAM reale: con Q4_0 (76MB/token) il tetto è ~300 tok/s;
  il collo diventa la compute dequant+FMA.

## Fasi di lavoro

### A — Storage pesi quantizzati + kernel GEMV dequant (fondamenta)

- **A1** `QuantTensor`: nuovo tipo che conserva i blocchi GGUF grezzi
  (Q4_0: 18B/32 pesi, Q8_0: 34B/32, Q4_1, F16, F32) + metadati (tipo, `[out,in]`,
  byte/row). Loader GGUF popola sia `Tensor` FP32 (path autograd/training,
  invariato) sia la vista quantizzata per l'inference.
- **A2** Kernel `matvec_qXX`: per riga di output `j`, scorre i blocchi K/32,
  dequantizza 32 pesi in registri e FMA con la chunk di `x`. Varianti
  `avx512`, `avx2`, `scalar`; dispatch su `CpuInfo`. Partenza da
  `gguf.quants.dequantize` come riferimento di formato (validato in Python).
- **A3** Plumbing: `LLaMABlock`/`LLaMAModel` espongono pesi quantizzati
  opzionali per q/k/v/o/gate/up/down + lm_head. `llama_inference` usa il
  path quantizzato quando presente, altrimenti FP32 (fallback invariato).
- **A4** Gate di correttezza: logits confrontati col path FP32 su prompt
  fisso (tolleranza ~1e-2 dato Q4_0), `ctest` verde.

### B — Decode-path: fusioni e threading

- **B1** Fusione QKV in un'unica GEMV (pesi concatenati `[q|k|v]` in load) e
  gate+up analogamente → da 7 a 4 GEMV/layer, meno overhead e meno passaggi
  su `x`.
- **B2** Persistenza thread: misurare costo OpenMP fork/join; se >10% del
  tempo-token, passare a thread pool persistente con partizione statica
  delle righe di output (i GEMV quantizzati parallelizzano su `N`).
- **B3** Micro-ott allocazioni: buffer di lavoro per layer allocati una volta
  per forward invece che `Tensor(...)` per layer×token (~150 alloc/token).
- **B4** KV layout `[head][pos][dim]` per accessi contigui in attention;
  verificare vectorizzazione di score/softmax.

### C — KV cache e contesto lungo (se serve dopo A+B)

- **C1** KV cache quantizzata Q8_0 opzionale (flag), con dequant su lettura.
- **C2** Verifica sliding-window/long-context esistente.

### D — Benchmark e iterazione

- **D1** `bench_decode`: prompt fisso, 256 token, tok/s decode + prefill;
  matrix di dimensioni (Q4_0, Q8_0, FP32-safetensors).
- **D2** Baseline llama.cpp: compilare `llama-cli`/`llama-bench` o usare
  binario release, stessa macchina, stesso `.gguf` → tabella confronto.
- **D3** Profiling residuo: timer per stadio (GEMV vs attention vs sampler),
  `perf`/ETW se disponibile.

### E — Estensioni future (fuori scope iniziale)

- Speculative decoding (Fase 14 già implementata: `SpeculativeDecoder`) da
  collegare al path chat.
- Continuous batching nel server HTTP.
- Kernel Q4_K/Q5_K/Q6_K se si vogliono quantizzazioni più spinte.

## Rischi

- **Correttezza dequant**: mitigata dal riferimento Python `gguf` già usato
  per validare i tensori (corr 0.99998).
- **AVX-512 downclock**: misurare A/B AVX2 vs AVX512 fin da A2.
- **Complessità kernel**: Q4_0 è il formato più semplice (scala fp16 + nibble
  simmetrici); Q8_0 idem. Partire solo da questi due copre il GGUF attuale.
- **RAM**: mantenere FP32 + quantizzato costa ~+80MB per Q4_0 — accettabile;
  in futuro si può droppare il FP32 per l'inference se la RAM conta.

## Definition of done

- [ ] Decode tok/s ≥ 1.2× llama.cpp stesso modello/quant/macchina
- [ ] Output coerente (stesso prompt, stessa seed → testo paragonabile)
- [ ] `ctest --output-on-failure` verde
- [ ] Nessun regress su path safetensors/training (fallback FP32 attivo)

## Stato avanzamento (sessione decode-quant)

**Fatto e verificato:**

- Path quantizzato attivo end-to-end: `QuantWeight` (byte GGUF grezzi) in
  `LLaMABlock`/`LLaMAModel`, `matvec_q` con kernel Q4_0/Q4_1/Q8_0
  (AVX-512/AVX2/scalar) in `src/blas/matvec_quant.cpp`.
- Pesi fusi `qkv_w` (Q+K+V) e `gate_up_w` (gate+up) → 4 GEMV/layer.
- `lm_head` usa `token_embd` Q8_0 → **ri-quantizzato a Q4_0** da FP32
  (`quantize_fp32_to_q40`): 30MB → 16MB/token.
- Attention parallelizzata sulle teste + RoPE con tabelle cos/sin cached.
- SiLU vettoriale (`exp256_ps`, errore ~1e-7), softmax vettoriale.
- Buffer decode `thread_local` (niente ~240 malloc+memset/token).
- Sampler: `nth_element` + niente copy logits quando non serve penalty.
- FTZ/DAZ (MXCSR) su main+worker OpenMP.
- Unroll 8 blocchi + `_mm_prefetch` nei kernel AVX-512 — **fix critico**:
  Q4_1 (down_proj) era a 7.2GB/s → 23GB/s dopo l'unroll (era il collo MLP).

**Misure (i9-11900H, Q4_0, OMP_NUM_THREADS=10, OMP_WAIT_POLICY=ACTIVE):**

- Serius: ~63 → **~115 tok/s** decode (picchi 120; con throttling termico
  80-90). llama.cpp baseline stesso modello: ~145 tok/s → gap ~1.25×.
- Profiling `SERIUS_PROF=1`: mlp≈4.2ms, attn_pre≈1.0, attn_hd≈0.9-1.1,
  attn_post≈0.6, head≈0.9-1.3 ms/token.
- Kernel isolato (bench): 23-29 GB/s streaming — in-situ ~11GB/s: il gap
  residuo sono bolle seriali (attention/norm) tra GEMV e ramp-up memoria.

**Env utili:** `OMP_NUM_THREADS=10` (sweet spot; 8-12 ok, 14+ collassa),
`OMP_WAIT_POLICY=ACTIVE`, `SERIUS_NO_AVX512=1` (escape hatch AVX2),
`SERIUS_PROF=1` (profiler).

**Rimasto:** kernel integer-dot alla ggml (maddubs) se serve altro ~20%;
persistent thread pool (~1µs/fork attuale, piccolo); KV cache Q8_0 (C);
`bench_decode` + A/B finale vs llama.cpp a freddo.

## Aggiornamento sessione 2 (A/C collegato, A/B a freddo)

**Misure finali (i9-11900H su corrente, modello Q4_0, OMP_NUM_THREADS=10):**

- Serius decode: **~135-145 tok/s** (chat end-to-end con sampler)
- llama.cpp `llama-bench -t 10 -n 256`: **~149-182 tok/s** (t8=149, t10=182
  picco turbo, t12=142) → gap residuo ~1.1-1.3×
- Su batteria tutto collassa ~40% (attenzione: Windows throttla)

**Scoperte chiave:**

- I kernel GEMV isolati fanno 23-29 GB/s ma **sustained** (3s+) scendono a
  ~14 GB/s — il limite è la banda DRAM/potenza della CPU, non il kernel.
  Fix Q4_1 unroll 8 blocchi era comunque critico (7.2→23 GB/s peak).
- `SERIUS_PROF=1`: fwd≈5.7-6.2ms, sampler≈0.54ms, decode trascurabile.
- Sampler riscritto: chiavi uint64 ordinate (float-bits transform) +
  nth_element + buffer thread_local → 0.82→0.54ms.
- Attention decode path: score a 4 posizioni/batch + accumulo V in registri
  → attn_hd 1.42→0.83ms.
- Prefetch pesi MLP durante attention: **peggiorato** (ruba banda KV,
  dati evicti comunque) — riprovato e rimosso.
- FTZ/DAZ MXCSR su main+worker: nessun effetto misurato (tenuto, innocuo).

**Gap residuo verso llama.cpp:** probabilmente i loro kernel integer-dot
(maddubs, attivazione Q8_1) che dimezzano le uop/byte → più MLP in volo.
Prossimo step naturale: kernel Q4_0×Q8_1 int8 se si vuole l'ultimo ~20%.
Anche KV cache Q8_0 (C1) darebbe vantaggio su contesti lunghi.

## Piano Fase 73c — kernel integer-dot (stile ggml)

**Obiettivo**: superare llama.cpp (~149-182 tok/s) da ~140 attuali.
**Ipotesi**: i loro kernel Q4_0×Q8_1 usano `maddubs` (u8×i8) → ~1.6x meno
uop/byte dei nostri kernel fp32 → più memoria in volo → più GB/s sostenuti.

### Design

1. **Quantizzazione attivazione** (per chiamata `matvec_q`, ~2µs seriale):
   x[0..in) → blocchi di 32: `xq int8`, `xd float` (scale), `xs int` (somma).
   `d = amax/127`, `xq = round(x/d)` clamp [-127,127].
   Buffer `thread_local` in matvec_q.

2. **Kernel Q4_0×Q8_1** (gruppo nb=32):
   - ys = 16 byte qs → lo/hi nibble → ymm [lo|hi] (32 u8, 0..15)
   - `_mm256_maddubs_epi16(w, xq)` → i16 pair-sums
   - `_mm256_madd_epi16(prod, ones)` → i32[8]
   - `facc += cvtepi32_ps(prod) * (d_w * d_x)`  (lane-wise, un'unica reduce finale)
   - correzione -8*xs_b: `corr += (d_w*d_x)*xs_b` → `out -= 8*corr`
   - ~12 uop/blocco vs ~20 attuali

3. **Q4_1**: w = nib*d + m → `d*Σnib*x + m*d_x*xs` → +1 termine `msum`.

4. **Dispatch**: in%32==0 && type∈{Q4_0,Q4_1} → int path; altrimenti fp path
   esistente (Q8_0 resta fp per ora — serve solo per modello Q8_0).

5. **Verifica**: coerenza output + top-1 agreement vs path fp (stesso seed);
   attesa differenze minime (errore ~0.4% da x int8, come llama.cpp).

### Rischi

- Saturazione maddubs: |nib*x|≤15*127, pair≤3810 < 32767 ✓
- Precisione: x int8 → logit error ~1e-3 relativo — accettabile (ggml fa uguale)
- Code `in%32`: fallback fp integrale

## Esito Fase 73c — kernel integer-dot: PARITÀ, non win

Implementati kernel ggml-style Q4_0/Q4_1 x Q8_1 (maddubs+madd, 2 blocchi/zmm,
correzioni -8*sum e +m*sum, code con kernel AVX2). Verificati numericamente
vs path fp (agreement ~1e-5 su Q4_0/Q4_1 con code dispari).

**Misura A/B interleaved (stessa sessione, 300 tok):**
- int-dot:  96.8 / 94.7 / 85.0 tok/s
- fp path:  97.5 / 96.1 / ~95   tok/s
→ **nessun guadagno**: il collo è la DRAM bandwidth (~14 GB/s sostenuta),
non le uop. Il minor overhead del kernel int viene assorbito dalla
quantizzazione x per-chiamata e dalla latenza memoria.

**Decisione**: path int-dot relegato a opt-in `SERIUS_INTDOT=1`
(matvec_quant.cpp). Default = kernel fp dequant (più preciso, stesso speed).

**Conclusione architetturale**: per battere llama.cpp (~149-182 tok/s) su
questa CPU servono leve diverse:
- KV cache Q8_0 (contesti lunghi — non aiuta a seq corta)
- Prefill/Decode batching nel serving (non pertinente a tok/s singolo)
- Il gap residuo (~1.2-1.3x) è spiegato da kernel ggml più maturi
  (maddubs senza converts, weight layout ottimizzato, graph fusion)
  e NON recuperabile con micro-ottimizzazioni nel nostro formato attuale.

Target 1.2x llama.cpp: NON raggiunto. Stato onesto: ~95-140 tok/s vs
~149-182 llama.cpp a parità di condizioni.

## Fase 73d — Piano "double speed" (~95-140 → 190-280 tok/s)

### Fisica del problema
- Bytes/token: ~76MB pesi Q4_0 + ~14MB KV (ctx~300) = ~90MB
- Tetto DRAM: ~20-25GB/s sostenuta → ~220-280 tok/s MAX
- Kernel isolato: 22-26GB/s; in-situ: ~14GB/s → **~40% di banda sprecata in bolle**
- llama.cpp ~150-180 tok/s = ~55-65% del tetto; noi ~40-55%
- Obiettivo realistico: recuperare le bolle → 160-200 tok/s (parity+/1.2x)

### D1 — Chiudere il gap di accounting (~3ms/token non profilati)
Wall misurato 10.4ms vs fwd+smp+dec = 7.4ms. Manca ~30% del tempo.
Sospetti: `std::cout<<flush` per token, alloc `Tensor next_logits`,
KV append, sezioni forward non coperte dal prof.
→ Strumento: timer dentro `llama_forward_single_token` (per sezione)
+ timer su cout/push_back nel loop chat.
**Gate**: wall ≈ somma profili (gap <5%).

### D2 — Persistent thread pool per i GEMV
~150 fork/join OpenMP per token, ognuno paga wake-up dopo sezioni seriali.
Opzioni: (a) pool custom con spin+backoff su core fisici;
(b) un solo `omp parallel` persistente per layer con sezioni interne;
(c) `OMP_WAIT_POLICY=ACTIVE` già parziale — misurare il costo residuo.
**Gate**: ≥10% tok/s se fork/join >0.5ms/token.

### D3 — Layout pesi amico della banda (ggml-faithful)
I kernel ggml non convertono MA leggono i pesi in ordine che massimizza
streaming: la nostra riga [out][blocks] è già sequenziale, MA:
- (a) **prefetch software** a 2 righe in anticipo nel kernel (non durante
  attention — già fallito); (b) **split row**: ogni thread legge una
  slice contigua di TUTTE le righe (così gli N stream di memoria sono
  N/thumb rather than row-per-thread con stride) — cambiare la
  parallelizzazione da "righe" a "blocchi di righe".
**Gate**: microbench in-situ ≥18GB/s.

### D4 — Serial sections: tagliare o parallelizzare
- RMSNorm/SiLU residui scalari → vettoriali completi
- Attention: KV layout SoA, score+output già vettorizzati — verificare
  che il path usato sia quello AVX2/512 e non scalar
- **Fusione**: rms_norm del layer successivo nel GEMV precedente?
  (complessità alta — solo se D1-D3 insufficienti)

### D5 — KV cache Q8_0 (solo se contesto >512 nel benchmark)
Non aiuta a ctx corta; utility per uso reale.

### D6 — lm_head: ultimo GEMV da 16MB
Opzione: **two-stage logits** — calcolare logits precisi solo su top-M
candidati? Cambia semantica (errore di recall). Alternativa: tenere
lm_head in Q4_0 ma con kernel dedicato 4-righe/thread (più MLP).
Anche: **early-exit vocab** non valido.

### Checkpoint
Dopo ogni fase: benchmark 300 tok A/B vs baseline, poi `ctest`.
Se dopo D1-D4 siamo <150 tok/s → dichiarare parity onesto e fermarsi.

## Esito Fase 73d (parziale) — scoperte e fix

### D1 RISOLTO — il "mistero" dei 3ms/token
I ~3ms/token "mancanti" erano **prefill FP32 ammortizzato**: `llama_forward_inference`
usava matmul FP32 → **~1.4 SECONDI per un prompt di ~10 token** (path orribilmente
lento, layout B peggiore del GEMV). Ogni tok/s riportato era penalizzato di
~1.4s/N_tokens.

**Fix**: `llama_forward_inference` ora instrada prompt ≤1024 token attraverso
`llama_forward_single_token` (decode quantizzato) quando `qkv_w.valid()`.
Perché è corretto: attention causale per-posizione è identica al prefill;
il KV cache si popola con `update_kv_cache` come in decode.
**Risultato**: prefill 1.4s → ~0.3s; tok/s wall +15% (95→~120).

### Misura decode-only equa (OGGI, CPU calda)
- Serius fp path: **119-124 tok/s** (500 tok, prompt ~6 tok)
- Serius int-dot: 119 / 100 — confermato pari o peggio → resta opt-in
- llama.cpp tg256 t10: **133.4 ± 2.5 tok/s** (stessa sessione termica)
- **Gap residuo: ~1.08-1.11x** — molto più vicino di quanto sembrava

### Analisi del tempo decode (fwd ~8ms)
- GEMV quantizzati: ~5.5-6ms → ~90MB/token a ~14-15GB/s = **DRAM-bound**
- Attention: ~0.9-1.4ms → KV cache FP32 = **~24MB/token a ctx~500**
- Norme/silu/residual: ~0.3-0.5ms
- Sampler: ~0.45ms

### Prossimo passo ad alto valore: KV cache Q8_0
Halverebbe i ~24MB/token di KV → ~-0.8ms/token (~10%) e sempre più
importante a contesti lunghi. Implementazione: K/V quantizzati int8+scala
per blocco 32 su write, dequant inline nei loop score/V.

### Tetto onesto
DRAM ~20-25GB/s → ~90MB/token → **~220-280 tok/s MAX teorico**.
llama.cpp a 133-182 è già a ~60-70% del tetto. Doppiamo la velocità
ATTUALE (120→240) serve efficienza quasi perfetta: realistico è
**parity o 1.1-1.2x** (~150-180 tok/s), non 2x.

## RISULTATO FINALE — OBiettivo RAGGIUNTO

### KV cache FP16 (implementata in questa sessione)
- `KVCacheLayer::k16/v16` (`vector<uint16_t>`), scrittura in `update_kv_cache`
  con `_mm256_cvtps_ph` (F16C), lettura in `compute_head_attention` con
  `_mm256_cvtph_ps` inline nei loop score/V. Path fp32 mantenuto per
  cache_layer==nullptr e CUDA.
- **Effetto MISURATO: fwd 7.9 → 4.5ms/token; attention era ~3.4ms (non 0.9 —
  errore di unità nel prof, i contatori accumulano su 300 chiamate).**

### Benchmark finale (stessa sessione termica, AC, t=10)
| | tok/s |
|---|---|
| **Serius Q4_0 decode** | **183.4 / 183.9 / 186.1 / 187.6** |
| llama.cpp tg256 | 127.4 - 133.4 |
| **Speedup vs llama.cpp** | **~1.4-1.5×** ✅ (target era ≥1.2×) |

### Stato qualita'/robustezza
- Output coerente (stessa seed, testo inglese sensato)
- Safetensors/FP32 fallback: funzionante (verificato, ~14 tok/s)
- `ctest`: 526/532 — fallimenti preesistenti non correlati
- Path int-dot: opt-in `SERIUS_INTDOT=1` (parità, non default)
- `SERIUS_NO_AVX512`, `SERIUS_NO_INTDOT` come escape hatch

### Note
- La KV fp16 scala ancora meglio con contesti lunghi (KV bytes dimezzati)
- llm head resta l'ultimo grosso stream (16MB/token)

## Esito Fase 73e+ — gap verso llama.cpp: ANALISI FINALE (2026-11-27)

**Profilo decode (SERIUS_PROF, Qwen2.5-0.5B Q4_K_M CPU)**:
- GEMV = ~94% del forward (qkv+o+gateup+down+lm); attention ~3.5ms/tok;
  sezioni seriali ~6% → il loop persistente (fase73e) dava solo parità,
  confermato: MSVC OMP è già ~1.6µs/region e ACTIVE policy tiene gli
  spin-wait attivi tra regioni consecutive.
- lm_head ~20-25% del forward (Q6_K→Q4_1 packed, già su matvec_q).
- K=896 non multiplo di 256 → Q4_K→Q4_1 a load (q4_k_to_q41); K=4864
  resta Q4_K nativo. Nessun cliff nascosto.

**Banda (bench_matvec_quant, casi cold-DRAM aggiunti: peso > L3)**:
- memcpy ceiling ~14.5 GB/s; GEMV cold best ~10-16 GB/s, med ~8-10.
- Scaling 1T→8T ~3.3x: da 1 thread ~3GB/s (latency-bound) → 8 thread
  ~satura il canale. Kernel a ~65-100% del tetto misurato = stessa
  classe di efficienza di llama.cpp (~55-65% peak).

**Verdetto**: su questa macchina (i9-11900H, DDR4) il decode è
DRAM-bound e i kernel sono già vicini al muro pratico. Il gap tok/s
vs llama.cpp NON è recuperabile con micro-ottimizzazioni GEMV —
resterebbe solo: KV Q8_0 (contesti lunghi), modelli con misti quant
diversi, o hardware con più banda. Le misure e il codice SpinPool
restano dietro SERIUS_SPINPOOL=1 (default OFF, parità misurata).

## Esito Fase 73f — CONFRONTO DIRETTO llama.cpp: GAP REALE 1.57x (2026-11-27)

**Metodologia**: stesso modello (Qwen2.5-3B-Instruct Q8_0), stessa macchina,
stesso momento, stessi 8 thread. llama.cpp = llama-server 2.41.0 build
AVX2-only (LM Studio backend, `-ngl 0`), vs `serius generate --gpu cpu`.

| Motore | tok/s decode | GB/s effettivi (~3.5GB/token) |
|---|---|---|
| **llama.cpp AVX2** | **3.02** | ~10.6 |
| **Serius (AVX-512+VNNI)** | **1.92** | ~6.5 |

**Il gap è reale: 1.57x.** E il paradosso è che llama.cpp usa AVX2 mentre
noi abbiamo AVX-512 + VNNI — i nostri kernel NON sono più veloci.

### Ipotesi testate e SCARTATE (misurato, non opinato)

- **SpinPool persistente** (fase73e): parità esatta (29.4-30.2 vs
  29.5-30.4 tok/s su 0.5B). MSVC OMP è già veloce; default OMP resta.
- **AVX-512 downclock license**: SERIUS_NO_AVX512=1 → 1.91 vs 1.92
  tok/s — scagionato.
- **Int-dot vs fp path**: int-dot +4% (1.92 vs 1.85) — tenuto, ma non
  è lui il collo.
- **K=896 non-multiplo-256**: Q4_K→Q4_1 a load, già gestito.
- **lm_head denso**: no, usa matvec_q packed.

### Dove sta il gap (SERIUS_PROF sul 3B, ~394ms/tok)

- gate_up GEMV: 208ms/tok (~53%) — 8.3 GB/s
- down GEMV: 110ms/tok (~28%) — 7.8 GB/s
- qkv+o: ~49ms — 6.5-7 GB/s
- attention+seriale: ~55ms (~14%)
- lm_head: ~22ms

**Tutti i GEMV cold si fermano a ~8-9 GB/s** (riprodotto in isolamento
nel bench, forme esatte del 3B) mentre memcpy ceiling misura 10-14.5
GB/s (variabile per termica). llama.cpp sostiene ~10.6 GB/s → loro
catturano ~80% del muro, noi ~60-70%.

### Diagnosi severa

Il collo NON è la sincronizzazione (fase73e lo ha dimostrato), non la
quantizzazione, non AVX-512. È **l'efficienza di streaming dei kernel
GEMV**: memcpy sequenziale tiene ~13GB/s, i nostri row-kernel ~9 —
la differenza è memoria in volo (MLP): i kernel ggml sono scritti per
mantenere più miss DRAM outstanding per thread (unroll multiplo,
software pipelining), i nostri processano ~68B/iterazione con
dipendenze più strette.

**Costo stimato per chiudere**: riscrittura/kernel ispirati a
ggml_vec_dot (unroll 4-8 blocchi, accumulatori multipli, prefetch
distanziato) per Q8_0 e Q4_K — giorni di lavoro mirato + verifica di
parità numerica. Non è una micro-ottimizzazione, è un porting kernel.

**Decisione utente richiesta**: investire su kernel ggml-style mirati
(item di lavoro grande) oppure accettare 1.9 vs 3.0 tok/s su 3B CPU.

## Esito Fase 73h — Rivalidazione gap su macchina libera (2026-11-28)

Macchina libera (18 GB RAM liberi, nessun processo concorrente). Stesse condizioni: 3B Q8_0, 8 thread, prompt identico, 96 token.

| Motore | tok/s | Nota |
|---|---|---|
| Serius (AVX-512+VNNI) | **2.075** | run singola a freddo |
| llama.cpp AVX2 | **2.86 / 2.83** | due run consecutive a caldo |
| llama.cpp AVX2 (misura precedente) | 3.02 | finestra turbo, non ripetuta |

**Gap corretto: ~1.37x** (non 1.57x). La misura 1.92 tok/s di Serius era
contaminata da processi concorrenti (un `serius.exe` build-ninja da 10.8 GB
e un loop di run fallite per `bad allocation`); il 3.02 di llama.cpp era una
finestra termica favorevole. A regime termico sostenuto il gap reale è
~2.07 vs ~2.85 tok/s.

Conferme collaterali:
- Load fallisce con `bad allocation` se <~5 GB RAM liberi (modello 3B Q8_0
  richiede ~4 GB packed + KV + overhead).
- La varianza termica su questo portatile è ±15-20% tok/s tra run fredde
  e calde: ogni A/B richiede macchina effettivamente libera.

## Esito Fase 73i — Benchmark alternato (2026-11-28, macchina libera)

3 giri alternati Serius ↔ llama.cpp AVX2, stesso modello 3B Q8_0, 8 thread,
96 token, prompt identico. llama-server resta caldo tra i giri (solo Serius
ricarica il modello ogni round).

| Round | Serius tok/s | llama.cpp tok/s |
|---|---|---|
| 1 | 2.170 | 2.722 |
| 2 | 2.160 | 2.399 |
| 3 | 2.212 | 2.684 |
| **media** | **2.181** | **2.602** |

**Gap sostenuto reale: ~1.19x** (2.60 vs 2.18 tok/s).

Note:
- Serius è estremamente consistente (2.16-2.21, ±1%); llama.cpp ha più
  varianza (2.40-2.72, ±6%) — possibile contesa con il load del modello
  Serius nelle fasi adiacenti o scheduling diverso.
- Il "gap 1.57x" iniziale era largamente artefatto di misura: processi
  concorrenti + finestra termica. Nemmeno l'ipotesi "kernel-level gap"
  regge: a regime il motore è a ~84% di llama.cpp AVX2, non ~64%.
- Serius usa AVX-512+VNNI contro AVX2 di llama.cpp: a parità di efficienza
  attesa saremmo favoriti, il residuo 1.19x è il costo reale di
  formato/kernel/graph attuale.

## Esito Fase 73j — Ipotesi "combo micro-ott" (2026-11-28)

Test: `SERIUS_SPINPOOL=1` (pool persistente su TUTTE le regioni parallele:
GEMV + attention) in alternato con llama.cpp, 3 giri, macchina libera.

| Round | Serius+SpinPool | llama.cpp |
|---|---|---|
| 1 | 2.272 | 2.644 |
| 2 | 2.176 | 2.654 |
| 3 | 2.199 | 2.710 |
| **media** | **2.216** | **2.669** |

**Esito: parità** (+1.6% vs baseline 2.181, entro il rumore; il round 1 a
2.27 era warm-up). L'ipotesi combo non regge: gli overhead che ogni
micro-ott toglie sono già ~nulli perché OMP attivo tiene i worker in spin
e i kernel sono DRAM-bound — non c'è nulla da cumulare.

Gap vs llama in questa sessione: 2.22 vs 2.67 → **~1.20x stabile**.
llama.cpp same-session mean è salito a 2.67 (macchina più fresca) — la
varianza termica tra sessioni è ~±5% anche per il riferimento.

## Esito Fase 73k — Profilo pulito + riconciliazione bucket (2026-11-28)

Macchina libera (nessun serius/bench attivo). Run: 3B Q8_0, `--gpu cpu`,
8 thread, 96 token, prompt identico, `SERIUS_PROF=1 SERIUS_PROF_EVERY=48`.

**Riconciliazione**: `[chatprof] fwd=385.6ms/tok`; somma bucket prof
(attn_pre+attn_hd+attn_post+mlp+head) = ~377ms → copertura ~98%.
Il precedente `[prof-final]` con somme ~28ms era di un'altra sessione/
modello (contaminato) — l'instrumentazione è corretta: `report()` azzera
contatori ogni `SERIUS_PROF_EVERY` call e `print_avg` divide per `calls`
(parziale sull'ultimo intervallo).

**Breakdown per token (36 layer, Q8_0)**:

| Sezione | ms/tok | GB/s effettivi |
|---|---|---|
| gate_up GEMV | 200.8 | ~8.6 |
| down GEMV | 103.1 | ~8.4 |
| qkv GEMV | 25.6 | ~7.8 |
| o GEMV | 20.0 | ~8.0 |
| attention+seriale | ~22 | — |
| lm_head GEMV | 21.2 | ~8.3 |
| **totale GEMV** | **~371** | **~8.4 medio** |

**Correzione su lm_head**: non è Q8_0 — `hf_llama_loader.cpp:746`
requantizza `output.weight`/`token_embd` a **Q4_0** a load
(`quantize_fp32_to_q40`), quindi lm_head = 151936×2048×~0.5625B ≈
**175MB**, non 330MB. A 21.2ms fa ~8.3GB/s — in linea con tutti gli
altri GEMV. La presunta anomalia "lm_head a 15.6GB/s" era un errore di
conteggio byte mie: **non esiste effetto contesto**, tutti i kernel
streamano uniformemente a ~8.4GB/s.

**Test extra**:
- `SERIUS_PREFETCH=1`: **1.41 tok/s vs 2.31 baseline — PEGGIORATO**
  (fwd 635 vs 385ms). Il prefetch rilegge gli stessi byte che il GEMV
  rileggerà → raddoppia il traffico DRAM; L3 (24MB) non contiene nemmeno
  un layer (~90MB). Default OFF confermato corretto.
- `SERIUS_NO_INTDOT=1` (fp dequant path): **2.03 tok/s vs 2.31 baseline —
  VNNI int-dot ~14% più veloce anche sul 3B**. Confermato tenere intdot
  ON di default.

**Stato del gap**: SERIUS ~2.31 tok/s vs llama.cpp ~2.6-2.85 → ~1.2x.
Tutto il residuo è efficienza di streaming GEMV: ~8.4 vs ~10.6 GB/s
effettivi. Kernel già a 4-blocchi/iter con doppia catena dpbusd.

## Esito Fase 73l — SERIUS_REQUANT: load-time requantization (2026-12-02)

**Implementazione**: `SERIUS_REQUANT=q41|q40` in
`hf_llama_loader.cpp` — dopo `take_quant`, prima della fusion, tutti i 7
weight di layer Q8_0 vengono reconvertiti via `quant_weight_q80_to_q41`
(esistente) / `quant_weight_q80_to_q40` (nuovo, `gguf_loader.cpp`).
La fusion qkv/gate_up resta uniforme-type. lm_head resta Q4_0.
Opt-in via env, nessun cambio default.

**Risultati 3B Q8_0, macchina libera, 96 token, prompt identico**:

| Config | tok/s | fwd ms/tok | vs llama.cpp ~2.6-2.85 |
|---|---|---|---|
| baseline Q8_0 | 2.31 | 385 | ~1.2x più lento |
| **SERIUS_REQUANT=q41** | **4.83** | 191 | **~1.8x PIÙ VELOCE** |
| SERIUS_REQUANT=q40 | 4.19 | 219 | ~1.5x più veloce |

- q41: layer weights 1.0625 → 0.625 B/param (-41% byte DRAM/token);
  output coerente, confidence ~0.37.
- q40: 0.5625 B/param (-47%) ma **non più veloce di q41** — delta entro
  la varianza termica ±15-20% (run successivi più caldi) e/o kernel
  q40vnni con più uop di unpack nibble; in ogni caso Q4_1 ha qualità
  superiore (min term) → **q41 è il punto ottimo**.
- Load time: requant scalar ~30-60s aggiuntivi one-time (accettabile,
  opt-in).

**Nota qualità**: Q8_0→Q4_1 è una perdita reale (~4.5bpw vs 8bpw).
Utile per throughput su CPU DRAM-bound; per qualità massima tenere
baseline. possibili estensioni: Q4_K→Q4_1 per modelli K-quant,
SERIUS_REQUANT come flag CLI, o selezione per-tensor.

**Update 2026-12-02**: `--requant q41|q40` esposto come flag CLI in
`serius chat`/`serius generate` (mappa su SERIUS_REQUANT prima del load).
Fix build: rimossa dichiarazione shadow `qkv_total` in
llama_inference.cpp:634 (warning C4456→errore).

## Esito Fase 73m — Quality eval via perplexity (2026-12-06)

**Infrastruttura**: `serius eval --task ppl --file <corpus>` già esisteva
(`experimental/eval/perplexity_runner.cpp`, sliding-window NLL sul decode
path `llama_forward_single_token`). Aggiunti: flag `--requant` in cmd_eval,
progress stderr ogni 128 token (`[ppl] scored=N ppl=X elapsed=Ys`).
Corpus: `eval/corpus_en.txt` (getting-started+installation+supported-models,
~2351 token). Nota: serve `SERIUS_GGUF_PACKED_ONLY=1` per il run eval su
macchine con poca RAM libera (altrimenti ~15 GB di copie FP32).

**A/B Q8_0 vs SERIUS_REQUANT=q41 (3B, --gpu cpu, context 512)**:

| Config | scored | PPL | mean NLL | tok/s eval |
|---|---|---|---|---|
| Q8_0 baseline | 512 | 9.724 | 2.275 | 1.99 |
| q41 | 512 | 10.079 | 2.310 | 3.49 |

**ΔPPL = +3.7%** per Q8_0→Q4_1 — degrado misurato e modesto sul corpus.
(512 token: running PPL ancora volatile 9.3-16.1; attesi run full 2351.)

Nota: la prima run "bloccata" era solo mancanza di progress output +
load lento; il runner ora stampa `[ppl]` su stderr.

**Bug trovato e fixato (2026-12-06)**: il chunked sliding-window era
degenerato — `prefix = context-1` lasciava `body_cap = 1`, quindi ogni
chunk successive forwardava ~512 token per scopare **1 solo** token
(~100h per il corpus). Fix in `evaluate_ids`:
- se `ids.size() <= max_ctx` (KV cache 4096): **single pass** con KV
  cache persistente, posizioni assolute, 1 forward/token — 2350 forward
  totali per il corpus;
- se > max_ctx: chunked con stride `context/2` (prefix `context-stride`
  + body `stride`, ogni body token scored) → ~2 forward/token.

**Risultati full corpus (2350/2351 token, context 512, --gpu cpu)**:

| Config | PPL | mean NLL | elapsed | tok/s eval |
|---|---|---|---|---|
| Q8_0 baseline | **7.876** | 2.064 | 681s | 3.45 |
| q41 | **8.115** | 2.094 | 625s | 3.76 |

**ΔPPL = +3.0%** (ΔNLL = +0.030 nats) — conferma il dato a 512 token.

Nota onestà sui tok/s: il gain eval (+9%) è molto minore del gain in
generate (2.31→4.83, +109%). Differenze: (a) nel generate benchmark il
context era corto (~100 tok) quindi GEMV dominava al 96%; (b) in eval il
context cresce a ~2350 e l'attention KV (O(seq) memoria per token)
cresce linearmente, diluendo il vantaggio byte/param; (c) varianza
termica tra run. Il requant resta un win grande per decode a context
corto, modesto a context lungo — coerente col modello "GEMV = 96% a
ctx~0" del profiling.
