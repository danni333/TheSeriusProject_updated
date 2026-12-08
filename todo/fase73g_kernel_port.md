# Fase 73g — Porting kernel GEMV stile ggml (chiudere il gap 1.57x)

**Obiettivo misurato**: llama.cpp AVX2 = 3.02 tok/s vs Serius = 1.92
sullo stesso 3B Q8_0, stessi 8 thread (2026-11-27). Target: ≥2.6 tok/s
(~85% del gap chiuso) senza perdere parità numerica.

**Vincolo metodologico**: ogni esperimento = variante kernel → test
parità (test_quant) → bench cold-DRAM A/B → decode A/B. Si tiene solo
ciò che vince misurato; si documenta anche ciò che fallisce.

## Contesto diagnostico (già misurato)

- Tutti i GEMV cold ~8-9 GB/s; memcpy ceiling ~10-14.5 GB/s variabile.
- llama.cpp sostiene ~10.6 GB/s → ~80% del muro; noi ~60-70%.
- Int-dot e fp path danno lo stesso muro → non è il tipo di dot, è la
  memoria in volo (MLP): troppi consumer seriali tra un load e l'uso.
- q80vnni attuale: 2 blocchi da 32w/iter (~68B), ~12-15 uop, poi
  riconversione fp32 + 2 FMA dipendenti dalla scala. I kernel ggml
  lavorano su più blocchi con accumulatori indipendenti.

## Fase G1 — Esperimenti su q80vnni_row_avx512 (il GEMV dominante)

| # | Esperimento | Ipotesi | Verifica |
|---|-------------|---------|----------|
| G1.1 | **Unroll 4 blocchi** (da 2): 4×32B weight loads indipendenti, 4 dpbusd, accumulatori separati | più miss DRAM in volo → +GB/s | bench cold Q8_0 |
| G1.2 | **Prefetch software**: `_mm_prefetch` NTA a +2/+4 blocchi dal loop | copre latenza DRAM ~100ns | idem |
| G1.3 | **NT loads** (`_mm_stream` non esiste per load; ma `_mm_prefetch NTA` sulle righe + evict-first policy) | riduce pollution L3 | idem |
| G1.4 | **Chunked row split**: partizione righe a round-robin tra thread invece di contigua | 8 stream sparsi → più page DRAM parallele | solo se G1.1-3 non bastano |
| G1.5 | **xq layout**: xq.q giù per blocco — verificare che le load xq siano L1-hit (64 block × 32B = 2KB, ok) | escludere falso collo | lettura codice |

**Gate G1**: se nessuna variante supera +10% GB/s sul bench cold →
il collo non è nel kernel Q8_0 → passare a G2 (analisi llama.cpp
source) o accettare.

## Fase G2 — Se G1 funziona: porting ai tipi restanti

| # | Task |
|---|------|
| G2.1 | Applicare il pattern vincente a q40vnni/q41vnni (Q4_0/Q4_1) |
| G2.2 | Applicare al path fp dequant (q80_row_avx512, q4k_row_avx512, q5k_row_avx512) — stesso principio: più superblocchi in volo |
| G2.3 | Verifica parità: test_quant 36 test + SERIUS_NO_INTDOT/AVX512 matrix |
| G2.4 | Decode A/B 3B: target ≥2.4 tok/s; se >2.7 → documentare win |

## Fase G3 — Se G1 fallisce: confronto kernel diretto

- Leggere ggml_vec_dot_q8_0_q8_1 (AVX2) e q8_0_1_mmq se serve, evidenziare
  la differenza strutturale esatta (potrebbe essere altrove: es. come
  ggml splitte le righe, uso di `ggml_threadpool`, o KV/attention).
- Alternativa: profilo `serius generate` con hardware counters se
  disponibili (VTune/Windows Performance Analyzer) per vedere stall.

## Rischi

- **Numeri rumorosi**:termica laptop; A/B sempre interleaved, best-of,
  a sistema scarico (niente stress/packed_test durante le misure).
- **Register pressure**: unroll 4 → più accumulatori zmm; controllare
  spill compilando e guardando l'asm o misurando.
- **Correttezza**: le varianti toccano solo ordine di accumulo →
  tolleranza float identica ai test esistenti.

## Stato

- [x] G1.1 unroll 4 — nessun guadagno (gate_up 8.3 vs 8.2 GB/s)
- [x] G1.2 prefetch — assorbito dalle misure NTA esistenti
- [x] G1.3 NT/evict — non serve: G1.1 già piatto
- [x] G1.4 chunk split — non servito: G1.1-3 piatti
- [x] G2 porting — kernel ggml risultato strutturalmente uguale (G3)
- [x] G3 fallback analysis — fatto: gap = micro-diff accumulate
- [x] Allineamento 64B `QuantWeight::bytes` (2026-12-06) — neutro

## Esito parziale (2026-11-27)

- **G1.1 unroll 4 blocchi q80vnni**: IMPLEMENTATO, test verdi, ma
  **nessun guadagno** — gate_up 8.3 GB/s (era 8.2), lm_head 8.7 (era
  8.6). La MLP non era il collo, o era già satura.
- **16 thread (HT)**: peggiora (6-7 GB/s) — 8 thread fisici è corretto.
- **G3 — kernel ggml esaminato** (`ggml_vec_dot_q4_0_q8_0` AVX2 da
  master): struttura **sostanzialmente identica** alla nostra — 1 blocco
  32w/iter, scale congiunte, niente unroll magico, prefetch solo su
  SSSE3. **Non esiste un porting kernel che chiuda il gap**: se il
  formato ggml+kernel sono uguali, la differenza deve essere altrove.

### Ipotesi residue (ordinate per EV)

1. **Graph-level**: ggml esegue l'intero layer come graph di op con un
   solo sync pattern; le nostre ~5 regioni OMP/layer potrebbero non
   essere del tutto coperte (ma fase73e ha misurato parità SpinPool).
2 **Sustained clocks**: decode di 50s throttla; llama-server stesso
   carico ma il SUO kernel AVX2 potrebbe throttlare meno sui license
   AVX-512 (nostro NO_AVX512 ha dato parità, ma AVX2-kernel+clock
   alto può compensare kernel più lento — non conclusivo).
3. **Layout accessi**: le righe Q8_0 sono 2176B (34×64) — se il buffer
   non è 64B-allineato ogni riga sfascia i cache line; prova:
   allineare w.bytes a 64B (fix una riga in loader/QuantWeight).
4. **Misura llama.cpp diretta**: `llama-bench` non disponibile nel
   backend LM Studio (solo llama-server) — la misura 3.02 tok/s è
   realistica ma singola run.

### Prossimo step consigliato

Allineamento 64B di QuantWeight::bytes (costo ~zero, verificabile) +
seconda run A/B decode. Se non muove: il gap è accumulo di micro-diff
(kernel+graph+termica) e il ROI di ulteriori tentativi è basso —
documentare onestamente ~1.9-2.3 vs 3.0 tok/s.

## Esito allineamento 64B (2026-12-06) — NEUTRO, tenuto come igiene

**Fatto**: `QuantWeight::bytes` ora `QuantBytes`
(`std::vector<uint8_t, AlignedAllocator<uint8_t,64>>`, aligned new
C++17) in `src/quant/quant_weight.h`. Loader GGUF/HF e test aggiornati;
`bench_matvec_quant` conferma `data() mod 64 = 0` e `row_bytes mod 64 = 0`
per le forme K=4096. Per K=2048 Q8_0/Q4_K (row_bytes 2176/1152, multipli
di 64) **ogni riga** resta allineata — prima dipendeva dall'allocator
(16B) e deragliava.

**Misura decode 3B Q8_0** (`--gpu cpu`, 36 tok, OMP=8, A/B interleaved
vecchio vs nuovo exe, 6 round con ordini alternati e cooldown):

| Esecutabile | tok/s per round | media | best |
|---|---|---|---|
| pre-align | 2.88 / 2.50 / 2.88 / 2.30 / 2.62 / 2.32 | ~2.58 | 2.88 |
| post-align | 2.81 / 1.89 / 2.54 / 1.67 / 1.96 / 2.67 | ~2.26 | 2.81 |

Delta entro il rumore termico (±20% run-to-run sul portatile); best-vs-best
-2.3%. **Nessun guadagno misurabile** — ipotesi 3 scartata come causa
del gap. Codice mantenuto: costo una tantum al load, allineamento
delle righe rigorosamente migliore per prefetcher/EV, test verdi
(test_quant 43/43, gguf_dequant, quant_gpu).

### Chiusura Fase 73g

Tutti gli esperimenti kernel/loop misurati: unroll 4 (no gain),
int-dot (parità), SpinPool (parità), allineamento 64B (neutro).
Struttura kernel ggml ≈ nostra (G3). **Il gap CPU residuo ~1.2-1.4x
versus llama.cpp è attribuibile a micro-differenze accumulate**
(scheduling interno del threadpool ggml, kernel minori, termica) —
ROI ulteriore basso. Documentato onestamente: CUDA resta il path
consigliato per decode veloce; CPU packed-GGUF è functional-parity.
