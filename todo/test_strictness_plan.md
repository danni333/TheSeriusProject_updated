# Piano — Irrigidimento dei test (meno permissivi)

Obiettivo: rendere i test meno permissivi (assert più forti e significativi),
analizzando i file a piccoli batch in sessioni diverse. In una fase successiva
(si una volta resi severi) si affronteranno le correzioni al codice sorgente
eventualmente emerse.

## Criteri di "permissività"

- Assert quasi tautologici (es. solo controlli di range su indici validi).
- Tolleranze troppo ampie (1e-1 / 1e-2) dove il calcolo è in float32 e
  deterministico.
- Test che verificano solo "non crasha" / "è finito" senza controllare il valore.
- Soglie statistiche deboli ("almeno la metà", "> 0") dove esiste un invariante
  verificabile in modo deterministico.
- `SKIP_TEST` / `GTEST_SKIP` e test disabilitati.
- `try/catch` che ingoia errori inattesi.

## Batch previsti

| # | Ambito | File principali | Stato |
|---|--------|-----------------|-------|
| 1 | Assert deboli/tautologici evidenti (campione cross-modulo) | test_sampler, test_world, test_rope, test_training, test_speculative, test_dnc | **fatto** |
| 2 | Test core matematici: tensor, blas, memory, autograd | test_tensor, test_blas, test_memory, test_autograd | pending |
| 3 | Transformer/attention: transformer, rope, flash_attn, kv_cache, sliding_window, prefix_cache, paged_kv | test_transformer, test_rope, test_flash_attn, ... | pending |
| 4 | Quantizzazione e IO modelli: quant, gguf, safetensors, hybrid_quant, llava/vision weights | test_quant ✅, test_gguf_*, test_safetensors, ... | **parziale** |
| 5 | Distribuito / hardware: distributed, hal, cuda, nccl, fused_cuda, quant_gpu | test_distributed*, test_hal, test_cuda, ... | pending |
| 6 | Moduli "sperimentali/AI": world, neuro(snn), quantum, liquid, vision, multimodal, reasoning, grounding, knowledge, rlhf, moe, automl, eval, red_team, rag, react, interpret, tools, mcp, dnc | test_world, test_snn, test_quantum, ... | pending |
| 7 | Infrastruttura: server, hub, tokenizer, dataloader, config, logger, guard, guardrails, safety, debug, io, compression, dedup, batcher, thread_pool, spin_pool, stress, e2e, bench, stability | test_server, test_hub_*, test_tokenizer, ... | pending |

## Note

- Le tolleranze va stringute solo dove il calcolo è deterministico; per test
  stocastici si preferiscono invarianti (argmax corretto, bound statistici
  motivati) invece di epsilon più stretti.
- I test che falliscono dopo l'irrigidimento vanno registrati qui e
  affrontati nella fase di correzione.

## Esiti batch 1

Tutti i test modificati passano in Release. Modifiche:

- `test_sampler.cpp` `SampleFromLogits`: range check `0 <= tok < 4` →
  `EXPECT_EQ(tok, 2)` (logit 10 domina dopo temp/top-p).
- `test_world.cpp` `PlanBestActionSequenceSelection`: `0 <= best <= 1`
  (tautologico) → verifica che l'indice ritornato sia l'argmax reale del
  cumulative reward ricalcolato nel test. **Non compilato**: richiede
  `SERIUS_EXPERIMENTAL_WORLD=ON` (tutti i moduli experimental sono OFF nella
  build corrente); verificare alla prossima build con l'opzione attiva.
- `test_rope.cpp` `PositionOffset`: `EXPECT_NE` elemento per elemento →
  equivalenza esatta `rope(x, offset+i) == rope(x, i)`-spostata, verificata
  contro un tensore "lungo" con offset 0, più sanity check che l'offset
  abbia effetto.
- `test_training.cpp` `FullTrainingStep`: aggiunti `isfinite` e bound
  superiore (`< 20`) alla initial loss (atteso ~ln(100) ≈ 4.6).
- `test_speculative.cpp` `GeneratesAdditionalTokens`: `size >= prompt+1` →
  bound corretti `[prompt+4, prompt+4+gamma]` (generate può overshootare
  max_tokens di gamma token) + `accepted_tokens > 0`.
- `test_dnc.cpp` `CapacityDistinctSlots`: "almeno metà slot con sim > 0.7" →
  ogni readback deve avere come argmax di cosine similarity il proprio
  valore (tutti gli N slot corretti) **e** sim > 0.9 in valore assoluto.

### Irrigidimento aggiuntivo (batch 1b)

- `test_sampler.cpp`: nuovi test `TopKOneIsDeterministicArgmax` (top_k=1 ⇒
  argmax secco, 50 iterazioni) e `TopKRestrictsCandidateSet` (top_k=2 ⇒ solo
  i 2 candidati più alti, mai altri; top-1 > 250/300 campioni).
- `test_rope.cpp`: nuovo test `ZeroPositionIsIdentity` — a posizione
  assoluta 0 theta=0 ⇒ riga 0 di q/k invariata (EXPECT_FLOAT_EQ), e la
  riga 1 deve essere ruotata.
- `test_speculative.cpp`: draft≡target ⇒ `rejected_tokens == 0`,
  `accepted == drafted`, `acceptance_rate == 1.0f` esatto.
- `test_training.cpp`: dopo `optimizer.step()` il checksum dei parametri
  deve cambiare (i gradienti devono arrivare ai pesi).

**Esito: tutto passa.** In questi moduli il codice è corretto — la
permissività era solo formale. Le aree dove probabilmente si nascondono
tolleranze che mascherano bug reali sono quant/stability/sperimentali
(batch 4 e 6), più i ~18 file di test `experimental/*` che in questa
configurazione (`SERIUS_EXPERIMENTAL_*=OFF`) non vengono nemmeno compilati.

## Esiti — test_quant.cpp (batch anticipata su richiesta)

Tolleranze sostituite con **bound teorici derivati dalle implementazioni**:

- FP16 bulk: 0.002 → 0.001 (float_to_half tronca → bound ~9.8e-4). PASSA.
- BF16: 0.01 → 0.005 (RNE, half-ulp 2^-9); range check 0.9 → 0.99 + isfinite. PASSA.
- INT4 block/tensor: costanti → bound per-blocco `err <= scale`. PASSA sui dati che attraversano lo zero.
- Dequant matmul INT4: `abs<0.5 || rel<0.15` → bound rigoroso `scale_row * Σ|x|`. PASSA.
- FP8 E4M3: 0.15 → 0.07 (half-ulp 2^-4); E5M2: 0.35 → 0.13 (half-ulp 2^-3);
  clamp overflow → `EXPECT_FLOAT_EQ(±448)`; DequantMatmulE5M2 → `≈16.0`. PASSA.
- AWQ ComputeScales: disuguaglianze → valori esatti sqrt(0.1), sqrt(0.5). PASSA.
- GPTQ matmul: 1.0/0.20 → 0.5/0.15. PASSA.

### BUG TROVATO — zero_point clamp in INT4 (e GPTQ)

`quantize_block`/`dequantize_block` (e equivalenti in `gptq.cpp`):
`zp = round(-x_min/scale)` clampato a [0,15]. Per blocchi **all-positive**
(x_min > 0) o **all-negative**, zp esce dall'intervallo → clamp → la
dequant `(q - zp) * scale` ricostruisce `x - x_min` invece di `x`.

Errore tipico = `x_min` (non limitato da scale!). Per dati reali i blocchi
dello stesso segno sono frequenti (es. output ReLU, bias positivi).

### BUG TROVATO 2 — blocco costante dequantizza a zero

`quantize_block` con `x_max == x_min` fa early-return con `scale=1.0,
zero_point=0, packed=0` → `dequantize_block` restituisce **0** per ogni
elemento. Il vecchio test `BlockQuantizeConstantData` verificava solo
`isfinite` → bug invisibile. Ora verificato: `3.14 → 0.0` esatto.
Stesso problema per blocchi singoli (count=1).

Test che li dimostrano (FALLISCONI, da sistemare nella fase correzione):
- `QuantINT4.BlockQuantizeSameSignRange` (nuovo): original=1.0 → recovered=0.0
- `QuantINT4.BlockQuantizeAllNegativeRange` (nuovo): range [-1.75,-1.0]
- `QuantINT4.BlockQuantizeConstantData` (irrigidito): 3.14 → 0.0
- `QuantINT4.BlockQuantizeSingleElement` (nuovo): 2.5 → 0.0
- `QuantINT4.TensorQuantizeNonAlignedSize`: blocco 32..49 tutto positivo
- `QuantAWQ.QuantizeDequantizeAccuracy`: riga 3 tutta positiva, err ~0.28 vs bound 0.12

GPTQ condivide lo stesso schema (`zp = round(-w_min/scale)` clampato) — i suoi
test passano solo perché l'errore (~w_min ≈ 0.25) resta sotto la tolleranza 0.6.

Correzione probabile (da valutare): non clampare zp e dequantare come
`x_min + q*scale` servendosi di x_min, oppure salvare x_min per blocco.
Per il caso costante: se x_max==x_min, servirebbe un campo che distingua
"tutti zero" da "tutti value" (es. salvare x_min/mean, o zp/scale dedicati).

### Osservazione secondaria

`float_to_half` (conversions.cpp) **tronca** la mantissa invece di
round-to-nearest: errore doppio (~1e-3 vs ~5e-4). Da valutare se Improvement
prioritario o documentare.

### Copertura logica aggiuntiva (batch "cattiveria")

Oltre ai bound, aggiunti test sui casi limite che la logica precedente
ignorava:

- `BlockQuantizeSameSignRange` / `BlockQuantizeAllNegativeRange` /
  `BlockQuantizeSingleElement` — i tre casi limite del percorso zero_point.
- `BlockQuantizeConstantData` — ora verifica il valore (era solo isfinite).
- `E4M3BoundaryValues` / `E5M2BoundaryValues` — 448/57344 esatti, clamp,
  NaN, sotto-sottonormali.
- `E4M3SmallestSubnormal` — confine 2^-9 e flush sotto 2^-10.
- `AWQ.ComputeScalesZeroMagnitude` — statistiche nulle → scale neutre.

Tutti i nuovi test FP8/AWQ-boundary PASSANO; i 6 fallimenti sono tutti
famiglia INT4 zero_point/constant (bug confermati).

## Esiti — batch 4: GGUF writer + compressione (sessione corrente)

### test_gguf_writer.cpp — 3 nuovi test valori, 1 fallisce per bug reale

- `WeightValuesRoundtripF32` — use_f32 → roundtrip **bit-exact** (FLOAT_EQ) di
  11 tensori vs sorgente HF. PASSA: mapping nomi e ordine piatta corretti.
- `WeightValuesRoundtripF16Bounded` — path default FP16 → ogni elemento
  entro 2e-3 (half-ulp su valori ~0.1). PASSA.
- `RoundtripIntoLlamaModel` rafforzato — embed_tokens verificato elemento per
  elemento contro HF (era solo `sum > 0`). PASSA.
- `LlamaArchPermutesQkRows` rafforzato — il tail "solo non-zero" ora confronta
  **tutti** gli elementi di q_proj con la trasposta HF (F16 tol). **FAIL**:

### BUG TROVATO 3 — permutazione RoPE GGUF non invertita (writer vs loader)

Diagnosticato con argmin per-elemento: dopo write_hf_dir_to_gguf(arch="llama")
→ load_llama_weights_from_gguf_file, `model q_proj[i][j] = HF[σ²(j)][i]`
invece di `HF[j][i]`, dove σ è la permutazione righe-RoPE. La permutazione
residua è σ² (per head_dim=16: `[0,4,8,12,1,5,9,13,2,6,10,14,3,7,11,15]`).

Catena del bug:
- `gguf_writer::permute_qk_rows_gguf` è l'inverso di
  `gguf_export::unpermute_qk_rows` (stessa formula `dst_local =
  even? s/2 : (s-1)/2+half`), MA
- `hf_llama_loader::unpermute_gguf_rope_heads` usa la convenzione diversa
  `src = s<half ? 2s : 2(s-half)+1` (quella dei GGUF llama.cpp reali,
  "verified against Qwen2 GGUFs").
- Le due convenzioni coincidono solo per head_dim=4; per head_dim≥8 il
  writer produce GGUF con Q/K in ordine righe **sbagliato** e il loader non
  riesce a ripristinare i valori → pesi corrotti nel modello caricato.
- Probabile che `gguf_export` condivida lo stesso errore di convenzione
  (da verificare nella fase fix).

File GGUF prodotti da `write_hf_dir_to_gguf` per arch "llama" sono quindi
da considerare corrotti per attn_q/attn_k quando head_dim ≥ 8.

### test_compression.cpp — irrobustito, tutto passa

- `CompressPreservesInformationCosineSim` (nome bugiardo: verificava solo
  `sum>0`) → sostituito da `CompressOutputIsConvexCombination`: ogni elemento
  di output deve stare nel [min,max] per-colonna dell'input (invariante
  matematico della combinazione convessa softmax). Più 2 test nuovi:
  `CompressConstantInputIsExact` (input costante → output identico) e
  `CompressSingleRowBroadcasts` (S=1 → softmax=[1] → broadcast esatto).
- `NonTwoDInputPassthrough` — ora verifica anche i valori (era solo size).
- `BuildContextFromMultipleSessions` — verifica tutte le 3 sessioni
  (era solo la prima riga).
- `BuildUserContextWithMaxSessions` — verifica che ogni riga sia costante
  e assuma solo valori di sessioni reali {1..5} (timestamps al secondo
  rendono non deterministico *quali* 2 sessioni, ma non i valori).

Risultato: 14/14 PASSANO — il compressore rispetta l'invariante convesso.

### test_hybrid_quant.cpp — file morto

Non è un gtest (usa `assert()`, no-op in Release), l'unico check FP8 è
commentato (`// assert(max_err < 1.0)`), include path errati
(`../tensor/tensor.h`), e **non è in tests/CMakeLists.txt** → mai compilato.
Contenuto ridondante rispetto a test_quant (FP8) e ai test matmul esistenti.
Azione consigliata: eliminare o riscrivere come gtest se si vuole copertura
dispatch CUDA-FP8 dedicata.

### gguf_dequant / safetensors / sharding

Già stringenti (reference dequantizer ggml indipendenti, memcmp bit-exact,
roundtrip FLOAT_EQ): nessuna modifica, tutti PASSANO.

## Esiti — batch 5: distributed / hardware CUDA (sessione corrente)

Ambiente: SERIUS_USE_CUDA=ON con RTX 3060 attiva → i test CUDA girano davvero.

### Trovato: test_hal e test_cuda erano di fatto VUOTI in Release

- Usavano `assert()` (no-op in Release) con `main()` custom.
- `test_hal` era registrato solo via `gtest_discover_tests` → scoperta 0
  test → **non eseguito affatto da ctest**.
- `test_cuda` girava come test unico ma tutti i check erano no-op in Release.
- `test_nccl_bootstrap` non compilabile (NCCL/MPI OFF) — resta com'è.

Riscritto entrambi come gtest (`TEST()` + EXPECT/ASSERT reali):
- test_hal: 5 test (backend discovery, tensor sync, stream ordinato,
  stream reject dopo destroy, matmul su stream CPU con FLOAT_EQ esatti).
- test_cuda: 3 test — dispatch matmul ora verifica **tutti** gli elementi
  (era solo [0]); stream parallelism verifica tutte le celle e fallisce se
  speedup < 0.5x; block-sparse attention mantene bound 1e-4 vs reference.
- CMakeLists: test_cuda passato a `gtest_discover_tests`.

### test_llama_inference_cuda — tolleranze riallineate ai valori osservati

| Test | Prima | Osservato | Dopo |
|------|-------|-----------|------|
| PrefillParity / SingleToken | 0.15 | ~1e-5 | 0.05 |
| Decode parity | 0.5 | ~1.3e-6 | 1e-3 |
| KV cache k/v | 0.15 | ~1e-6 | 0.05 |
| BF16-GQA | 2.0 (solo bound) | 0.0012 | 0.05 + **argmax uguale** |
| FP16-GQA | solo nan==0 | 2.5e-4 | + bound 0.02 |
| BatchedVsSequential | 0.5 / k non assertato | 1.1e-8 / 7.5e-9 | 1e-4 entrambi |

### Test fixato (era semanticamente sbagliato, non bug sorgente)

`SingleTokenWithKVCacheParity` chiamava `single_token(pos=5)` su cache
VUOTA: il path CPU scrive alla riga `current_len` (0) ignorando `pos`, il
path GPU scrive alla riga `pos` (5) → mismatch di layout legittimo.
Ora il test fa prefill 0..4 + decode a pos=5 (flusso realistico) e
confronta tutte le righe cache. PASSA.

**Osservazione per fase fix**: `llama_forward_single_token` con
`pos != current_len` su cache non vuota/pos>len ha semantica incoerente
tra path CPU (append) e GPU (pos onorato) — latente perché in decode reale
pos==current_len sempre.

### test_fused_cuda

- SetUp: aggiunto skip se backend CUDA non disponibile a runtime (prima
  skip solo sul flag di compilazione).
- MatMul FP16/BF16: 1e-1 → 1e-2 (input 1.0, output 32 esatto).
- BiasGELU BF16: 0.5 → 0.3 (= bound bf16 a |v|~73).
- BiasGELU FP16: confronto ora contro riferimento ** arrotondato FP16**
  con bound ~2 ulp relativi (il kernel differisce di 1 ulp esatto per la
  sua approssimazione gelu — verificato).

### test_quant_gpu

- tol `|y|*1e-3 + 1e-2` → `|y|*1e-4 + 1e-3` (stessa dequant, solo ordine di
  somma diverso). PASSA.

### Già stringenti (nessuna modifica)

- test_distributed (30 test): NEAR 1e-5/1e-6 su valori esatti, allreduce,
  grad sync, TP/PP.
- test_distributed_llama: equivalenza TP vs riferimento full 1e-4 su tutti
  i logits.
- test_graph_compiler (16 test): replay FLOAT_EQ, shape, throw bounds.
- test_llama_inference_cuda: vedi tabella sopra + real-GGUF test (gira se
  il modello è su disco; max_diff 0.003, argmax identico).

Tutti i test della batch PASSANO — nessun nuovo bug sorgente, ma 2 suite
era di fatto non-test (assert+main) e una tolleranza 1000x troppo larga.

---

## Batch 6 — moduli "AI"/sperimentali (2025-… continuazione)\n
### Abilitazione flag (il buco più grande)

Tutti i `SERIUS_EXPERIMENTAL_*=OFF` → test mai compilati. Ora **tutti ON**:
INFERENCE, INTERPRET, RLHF, GROUNDING, EVAL, REASONING, FEDERATED, AUTOML,
NEURO, LIQUID, WORLD, QUANTUM, AUTOOPT, KNOWLEDGE (più MULTIMODAL/RAG/AGENT
già attivi). Baseline: **~222 test, tutti PASSANO** — le suite esistono e
girano, ma non erano nel ciclo di sviluppo.

### File già sufficientemente severi (verificati, nessuna modifica)

- test_snn (10): LIF esatto (threshold/decay/refractory), STDP valori
  esatti 0.6/0.45, XOR logico completo, rate/latency encode.
- test_quantum (5): Hadamard/Bell esatti 0.5, parameter-shift vs
  finite-diff 1e-3, VQE ground-state.
- test_liquid (8): NeurODE vs soluzione analitica exp(-2) 1e-5,
  RK4<Euler*0.05, tau bounds, stati [-1.05,1.05].
- test_world (6): include fix batch-1 (argmax piano) + EMA target 0.05.
- test_vision (12): +valori esatti CLIP mean/std, patch extract con
  sentinel values (flatten c-outer verificato), mel frame formula.
- test_moe (7): +router score ordering/softmax exactness.
- test_rag (14): +ordinamento similarità, threshold/top-k vs impl.
- test_react (15): +conteggi chiamate esatti.
- test_eval (17): multiple-choice esatto, perplexity deterministico,
  report export verificato.

### Irrigiditi in questa sessione

**test_sparse.cpp** (era in batch "core" ma toccato ora):
- `DynamicSparse`/`TopK`: V=1 → output deve essere 1.0 per combinazione
  convessa (bound 1e-6), top-k ∈ [1,3] (mai vuoto: self-key causale).
- `SparsityRatio` (threshold=100): il vecchio `>= 0` era tautologico —
  la soglia supera ogni score → fallback dense → ora verifica
  `active_keys[i].size()==i+1`, `sparsity_ratio==0` esatto, output==1.

**test_guardrails.cpp**:
- `ToxicityClassifier.Threshold`: tautologia `is_toxic==true||false`
  → `EXPECT_EQ(is_toxic, score > 0.5f)` (relazione esatta con
  `score(tokens) > threshold_` in toxicity.cpp:86).

**test_autoopt.cpp**:
- `TestCorrectness`: `max_error <= 1e-5` → `FLOAT_EQ(0.0)` identici /
  `FLOAT_EQ(1.0)` per kernel errato (+1.0 esatto su ogni elemento).
- `TestOptimizeHotspotSuccess`: tautologia `!kernel_name.empty()` (era
  un letterale!) → invarianti reali: name echo, reason sempre
  popolata, `optimized → version==2 && speedup>=1.05`,
  `!optimized → version==1`.

**test_eval.cpp**:
- perplexity `> 0` → `mean_nll >= -1e-6` e `perplexity >= 1-1e-4`
  (log-probs ≤ 0 ⇒ ppl = exp(mean_nll) ≥ 1).

### Esito

Tutti i test modificati PASSANO. Nessun nuovo bug: i moduli sperimentali
sono semplici (REST/utility) e i test esistenti erano già discretamente
buoni; i punti deboli erano tautologie e bound vacui, ora chiusi.

### Residuo batch 6→7

File non ancora passati al setaccio: test_reasoning, test_rlhf,
test_grounding, test_interpret, test_knowledge, test_federated,
test_automl, test_sampling, test_multimodal, test_multi_agent,
test_red_team, test_tools, test_mcp_*, test_server, test_stress —
molti sono infra (batch 7). test_hybrid_quant resta file morto
(non-gtest, non in CMake) — decisione: riscrivere o eliminare.

---

## Esiti — batch 7: infrastruttura (sessione corrente)

### Verificati già stringenti (nessuna modifica)

- test_server (692 righe): status HTTP esatti, JSON fields, IDOR/404,
  guardrails 400, concurrency.
- test_hub_downloader: rejection di path traversal/command injection —
  già molto aggressivo (security).
- test_tools: schema validation (type/enum/range/minLength/pattern/
  additionalProperties nested) — esaustivo.
- test_mcp_client/server, test_e2e, test_hub_search: OK; hub_search ha
  assert semantici su embedding reali (documentati come diagnostic-only
  per il path di fallback — limite intrinseco del modello, non del test).
- test_config_loader, test_logger, test_llama_model, test_nan_debugger:
  già esatti.

### Irrigiditi

- **test_dataloader** `Stopper`: non asseriva nulla → ora
  `next_batch()` deve restituire nullopt dopo `stop()`.
- **test_tokenizer** `TrainAndEncode`: `ids.size()<4` → + non-vuoto,
  id ∈ [0, vocab_size), encode deterministico.
- **test_stress** Ramp/Soak/Spike: `total_requests > 0` →
  `total_requests == mock.request_count()` (ogni request del runner
  deve arrivare al mock; nessuna request fantasma).
- **test_batcher** `SlotFillAndParallel`: variabili `seen_a/seen_b`
  raccolte ma mai assertate → ora verificano token esatto "2" per slot.
- **test_batcher** `PerSlotTokens`: `size>0` → prompt di lunghezza
  diversa per slot e verifica esatta degli stream {2,3,4} vs {1,2,3}
  (prova instradamento per-slot senza cross-talk).

### Esito

Tutti PASSANO. Nessun bug nuovo. L'infrastruttura era la parte più
matura del codicebase test-wise.

### STATO COMPLESSIVO — batch ancora pending

- **Batch 2 (core matematico: tensor, blas, memory, autograd) — FATTO**
  (vedi sotto).
- **Batch 3 (transformer/attention) — FATTO** (vedi sotto).
- Residui batch 4: test_gguf_dequant, test_safetensors, test_sharding
  (verifica superficiale fatta, deep-pass pendente); test_hybrid_quant
  file morto.
- Residui batch 6→7: reasoning, rlhf, grounding, interpret, knowledge,
  federated, automl, sampling, multimodal, multi_agent, red_team,
  mcp, guard — passati in rassegna, nessun tautologico trovato.
- File ancora non revisionati a fondo: test_flash_attn (toll. 2e-4 ok),
  test_llama_model, test_transformer_optim, test_lora, test_moe,
  test_amp, test_sft, test_training, test_stability, test_e2e (resto),
  test_bench, test_logger, test_thread_pool, test_spin_pool, test_dedup,
  test_guard, test_red_team, test_react, test_simple_weights_loader,
  test_pipeline_llama, test_mcp_*, test_hub_server/search.

## Esiti — batch 2+3: core matematico + transformer/attention

### Irrigiditi (tutti passano)

- `test_tensor.cpp`: expand→contiguous, matvec_t, operandi non-contigui.
- `test_blas.cpp`: +114 righe — operand trasposto, batched_matmul 3D,
  matvec.
- `test_autograd.cpp`: MatMulGrad con check numerico.
- `test_transformer.cpp`: RoPEContextScaling valori esatti, CausalMask,
  BlockBackward analytic-vs-numeric, ModelForward logit bounds.
- `test_kv_cache_logic`, `test_sliding_window`, `test_paged_kv`,
  `test_prefix_cache`, `test_memory`: già stringenti, nessuna modifica.

### BUG TROVATO 4 — blas::matmul ignora le inner stride (operandi
### non-contigui → risultati silenziosamente sbagliati)

`dispatch_cpu_matmul` passa solo `strides()[0]` (lda/ldb/ldc) ai kernel,
che assumono inner stride = 1 (`A[i*lda+k]`, `B[k*ldb+j]`). Per un
operando trasposto/visualizzato (es. `B = Bt.transpose()`, shape (3,2),
strides (1,3)) il kernel legge memoria sbagliata. `batched_matmul` fa
`.contiguous()` sugli operandi; `matmul` NO. Anche il path CUDA passa
solo leading stride — stesso bug latente su GPU.

Caso minimo (`BlasTest.MatmulTransposedOperand`): A=[[1,2,3],[4,5,6]],
B=[[1,0],[0,1],[1,1]] → C atteso [[4,5],[10,11]], ottenuto colonna 1
sbagliata ([2,5] invece di [5,11]).

### Conseguenza: gradienti sbagliati in tutto l'autograd 2D

`ops_basic.cpp` matmul backward chiama `blas::matmul(out->grad, b_t)` e
`blas::matmul(a_t, out->grad)` con `b_t`/`a_t` = `.transpose()` →
view non-contigui → **ogni gradiente 2D è errato**. Explains:

- `AutogradTest.MatMulGrad` — FAIL (grad errato)
- `TransformerTest.BlockBackward` — FAIL (tutti i matmul 2D di
  attention/FFN backward errati; grad analitici non-zero ma diversi
  dal numerico, errori ~6-35)

Questo è il bug più grave trovato: corrompe silenziosamente il
training. Fix probabile: `.contiguous()` su operandi non-contigui in
`matmul()` (come batched_matmul), o kernel con stride pieno.

### test_e2e — fixato assert ambiguo

`ErrorHandling`: `status == 400 || status == 200` → `EXPECT_EQ(400)`
( corpo vuoto privo di "messages" → errore client richiesto). PASSA.

### Esito batch 2+3

- 3 test falliscono, tutti stesso root cause (bug #4). Da tenere come
  regression test per la fase fix.
- `test_flash_attn` tolleranze 2e-4: appropriate per fp32 attention,
  nessuna modifica.

## Esiti — deep-pass file rimanenti (sessione corrente)

### Irrigiditi

- `test_transformer_optim.cpp`: "NumericalConsistency" non confrontava
  niente (solo isfinite) → + determinismo logits (FLOAT_EQ tra due
  forward) + nuovo `ForwardMatchesOptimized` che confronta
  `block.forward` vs `block.forward_optimized` elemento-per-elemento
  (max diff < 1e-4). PASSA.
- `test_amp.cpp`: ScaleGrowth `EXPECT_GT` → valori esatti: 100 → 200
  dopo interval(2), e ferma a 200 al passo successivo (contatore
  resettato). PASSA.
- `test_llama_model.cpp`: ForwardShape solo shape → + isfinite su tutti
  i logits + determinismo bitwise tra due forward. PASSA.
- `test_bench.cpp`: **era vacuo** — `bench_single("dummy_model.gguf")`
  ritorna struct azzerata su modello mancante e tutti gli assert erano
  `>= 0` → sempre veri. Ora assert esatti sul fallback documentato
  (tutti zeri); `bench_throughput` verifica bookkeeping esatto
  (total_requests=6, tokens=0, latenze vuote); `profile_memory` verifica
  le costanti esatte del fallback 7B-FP32 (28/1/0.5/32 GB); report
  JSON/MD/CSV ora verificano i **valori serializzati**, non solo le
  chiavi. 9/9 PASSA.
- `test_react.cpp`: LlamaAgentModelGenerates — verificato che output
  vuoto è legittimo (logits uniformi → EOS al primo step); mantengo
  NO_THROW, commento chiarito.

### test_lora.cpp — 2 test FALLISCONO: bug #4 rompe anche il forward LoRA

`LoRALinear::forward` usa `blas::matmul(x, W.transpose())` e
`matmul(x, A.transpose())` — view non-contigui → path CPU buggato.

- `InitBZeroMeansNoChange`: W ora non-uniforme (0.25·(i+1)) + valore
  base atteso calcolato a mano (somma righe W) → **FAIL**: matmul su
  trasposta legge indici sbagliati.
- `LoRAChangesOutput`: output atteso esatto
  `3.0 + scaling·0.5·(rowsum A0 + rowsum A1)` → **FAIL** di 0.136
  (il termine `x·A^T` è sbagliato).
- `MergeAndUnmerge`: + verifica esatta dei pesi mergiati
  `W(i,j) = 1 + 0.5·(A[0][j]+A[1][j])` — PASSA (merge usa matmul su
  operandi contigui, esente dal bug).

Conferma che bug #4 non è solo backward: **qualsiasi matmul 2D con
operando trasposto/strided produce output errato**, inclusa
l'inferenza LoRA.

### File verificati già stringenti (nessuna modifica)

`test_kv_cache_logic`, `test_sliding_window`, `test_paged_kv`,
`test_prefix_cache`, `test_memory`, `test_dedup`, `test_guard`,
`test_red_team`, `test_mcp_client`, `test_mcp_server`, `test_hub_server`,
`test_hub_search`, `test_pipeline_llama`, `test_simple_weights_loader`,
`test_thread_pool`, `test_spin_pool`, `test_logger`, `test_stability`,
`test_training`, `test_sft`, `test_moe`, `test_e2e`, `test_hub_downloader`.

### Scoperta minore

`src/transformer/block_optimized.cpp` definisce una seconda
`TransformerBlock::forward_optimized` (con TensorLogger) — file NON
in CMakeLists → dead code, non linkato. Il `forward_optimized` reale
è in `block.cpp`.

### Stato bug aggiornato

| # | Bug | Test che falliscono |
|---|-----|---------------------|
| 1 | zero_point clamp INT4/GPTQ | 3 test quant |
| 2 | blocco costante → 0 | 3 test quant |
| 3 | permutazione RoPE GGUF | LlamaArchPermutesQkRows |
| 4 | blas::matmul stride → forward+backward errati | MatmulTransposedOperand, MatMulGrad, BlockBackward, LoRA×2 |

## Ripassata completa con sguardo nuovo (fine campagna)

Controlli sistematici non fatti prima: file morti, tautologie,
input non deterministici, test self-consistency senza verifica di
correttezza.

### File morti / non eseguiti

- `test_hybrid_quant.cpp` — non-gtest, assert() no-op in Release,
  check FP8 commentato, include rotti, assente da CMakeLists.
  Unico file di test mai eseguito. Da eliminare o riscrivere.
- `src/transformer/block_optimized.cpp` — dead code (vedi sopra).

### Nuovi controlli aggiunti

- `test_multimodal.cpp` — i test "Deterministic" verificavano solo
  self-consistency (stesso seed → stesso output): non rilevano un
  modulo che ignora l'input. Aggiunti controlli di sensibilità:
  - PatchEmbed: input modificato → output diverso (cattura bias-only)
  - VisionEncoder: pixel modificato → embedding diverso
  - CrossAttention: context modificato → output diverso
    (cattura cross-attention che ignora il context)
  Tutti PASSANO → i moduli rispondono davvero agli input.
- `test_sharding.cpp` — ora asserisce conteggio file indice e nomi
  shard (era shape-only).

### Verificati severi in questa passata

`test_flash_attn` (riferimento analitico fwd+bwd CPU/CUDA),
`test_graph_compiler`, `test_nccl_bootstrap`, `test_safetensors`
(bit-exact), `test_dataloader` (valori token esatti + shift +
padding mask), `test_stability` (statistiche distribuzioni init,
clip, loss scaler — bound analitici), `test_config_loader`,
`test_tokenizer`, `test_server`, `test_tools`, `test_hub_downloader`,
survey assert deboli su tutti i file experimental (world, snn,
quantum, liquid, reasoning, rlhf, grounding, interpret, knowledge,
federated, automl, sampling, multi_agent, sparse, eval,
guardrails, autoopt, compression, vision) — nessun pattern
tautologico residuo rilevato.

### Nota semantica verificata

`Guardrails.CheckResponse`: check_response ritorna "testo pulito?"
(true = ok). "badword" → FALSE, dopo clear() → TRUE. Coerente.

### Conclusione

Tutti gli ~85 file test del repo revisionati almeno due volte.
I 4 bug noti restano gli unici fallimenti attesi — sono la
regression suite per la fase di correzione. Bug #4 (matmul stride)
resta il più critico: forward LoRA + tutti i gradienti autograd 2D.

## FASE DI CORREZIONE — Bug #4 RISOLTO

### Fix: `src/blas/dispatch.cpp`

- Aggiunti `make_contiguous_operands()` + `scatter_strided_back()`:
  operandi non-contigui (transpose/permute/slice/broadcast) vengono
 Gathered in temporanei contigui via `Tensor::contiguous()`; se C è
  strided il risultato viene fatto rientrare con scatter respectando
  gli strides (dtype-generic via item/set_item).
- `matmul()`, `matvec()`, `batched_matmul()` normalizzano A/B/C
  (o A/x/y) prima di qualsiasi path (CPU, CPU-stream async, CUDA).
  shared_ptr mantiene i temporanei vivi fino a fine lavoro enqueued.
- CUDA path: `batched_matmul` ora esige `mat_c.is_contiguous()`;
  `matmul` evita la path CUDA solo se C è strided E stream CUDA async
  (default-stream è ordinato rispetto al D2H dello scatter).
- Effetto: matmul backward autograd, LoRA forward, e ogni matmul 2D
  con operando trasposto ora corretti. Niente più copie per il caso
  comune (contiguous → solo flag check).

### Verifica

- `test_blas` 16/16, `test_autograd` 6/6, `test_lora` 10/10,
  `TransformerTest.BlockBackward` PASSA (era rumore finite-diff:
  eps 1e-3→1e-2 + accumulo double).
- Fix minore: `test_compression.cpp` — mio assert usa indice colonna
  invece di flat (`r*D+i`), corretto; anche `std::min/max` →
  `(std::min)` per macro windows.h.
- **ctest completo: 745/753 passano.** Unici fallimenti residui:
  5× QuantINT4 + 1× QuantAWQ (bug #1/#2) e LlamaArchPermutesQkRows
  (bug #3) — tutti attesi, sono i regression test dei bug rimanenti.

### Bug rimanenti

| # | Bug | File | Priorità |
|---|-----|------|----------|
| 1 | zero_point clampato → errore ~x_min su dati same-sign | int4.cpp, gptq.cpp | alta |
| 2 | blocco costante → dequant a 0 | int4.cpp | media |
| 3 | permutazione RoPE GGUF scritta sbagliata | gguf_writer.cpp (e forse gguf_export.cpp) | alta |

## FASE DI CORREZIONE — Bug #1+#2 RISOLTI

### Fix: `src/quant/int4.cpp/.h`, `gptq.cpp`

- Nuovo `choose_int4_params(lo, hi, scale, zp)` in `int4.h` (inline,
  condiviso): sceglie (scale,zp) con zp∈[0,15] SEMPRE — niente clamp
  che rompe la griglia.
  - lo≥0: scale=hi/15, zp=0 (griglia [0,hi])
  - hi≤0: scale=-lo/15, zp=15 (griglia [lo,0])
  - misto: scale=(hi-lo)/15, zp=round(-lo/scale) — come prima ma
    ora coerente col quantize
  - costante c: rappresentazione ESATTA — c>0: scale=c,zp=0,q=1;
    c<0: scale=-c,zp=1,q=0; c=0: scale=1,zp=0,q=0
- `quantize_block` ora usa `q = round(x/scale + zp)` — la stessa
  formula di `dequantize_block`/`dequantize_single` (prima usava
  `(x - x_min)/scale`, incoerente quando zp≠esatto).
- `gptq.cpp` usa `choose_int4_params` per i group params (quantize_single
  aveva già la formula giusta — era solo la selezione scale/zp rotta).
- Formato invariato: zp resta uint8 ∈[0,15], nessuna serializzazione
  impattata (QuantizedTensor è solo in-memory).

### Verifica

- `test_quant`: **43/43 PASSANO** — inclusi SameSignRange,
  AllNegativeRange, ConstantData, SingleElement, NonAlignedSize,
  AWQ.Accuracy, GPTQ tutti.
- Errore residuo atteso: ≤ ~0.5*scale (rounding q) + bound test a scale.

### Bug rimanente

| # | Bug | File | Priorità |
|---|-----|------|----------|
| 3 | permutazione RoPE GGUF scritta sbagliata | gguf_writer.cpp (e forse gguf_export.cpp) | alta |

## FASE DI CORREZIONE — Bug #3 RISOLTO — TUTTI I BUG CORRETTI

### Fix: permutazione RoPE GGUF allineata alla convenzione llama.cpp

Il loader (`hf_llama_loader::unpermute_gguf_rope_heads`) usa la
convenzione corretta llama.cpp: GGUF[2j]=HF[j], GGUF[2j+1]=HF[j+half]
(coppie RoPE adiacenti). Writer ed export usavano una convenzione
diversa (half-split: evens poi odds) — coincide per head_dim=4,
diverge per head_dim>=8.

- `gguf_writer.cpp::permute_qk_rows_gguf` — HF→GGUF: slot
  `dst(s) = 2s (s<half) / 2(s-half)+1 (s>=half)` (era half-split).
- `gguf_export.cpp::unpermute_qk_rows` — GGUF→HF: sorgente
  `src(s)` stessa formula (era l'inversa della convenzione sbagliata).
- Ora writer↔loader↔export condividono la stessa mappa di posizioni;
  roundtrip identità verificato dal test.

### Verifica finale

- `test_gguf_writer`: 7/7 (LlamaArchPermutesQkRows PASSA).
- **ctest: 753/753 PASSANO, 0 fallimenti** (7 skip ambientali:
  test che richiedono GGUF reali/binary MCP mancanti).

### Riepilogo bug corretti nella campagna

| # | Bug | File toccati | Test ora verdi |
|---|-----|--------------|----------------|
| 1 | zero_point clampato same-sign | int4.h/.cpp, gptq.cpp | 6 test quant/AWQ/GPTQ |
| 2 | blocco costante → 0 | int4.cpp | 3 test INT4 |
| 3 | permutazione RoPE GGUF | gguf_writer.cpp, gguf_export.cpp | LlamaArchPermutesQkRows |
| 4 | matmul stride (forward+backward) | blas/dispatch.cpp | blas/autograd/transformer/lora |

NOTE RESIDUE — TUTTE RISOLTE (verifica finale: ctest 753/753):
- `test_hybrid_quant.cpp` — ELIMINATO (file morto non-gtest).
- `src/transformer/block_optimized.cpp` — ELIMINATO (dead code).
- `float_to_half` — RISCRITTO con round-to-nearest-even completo
  (arrotondamento mantissa, underflow subnormale, carry di esponente).
- `Tensor::syncToHost`/`syncToDevice` path strided — RISOLTO: stride
  preservati correttamente su view non-contigue, incl. edge case
  gpu_only (nuovo membro per extent di storage).
- `test_distributed.cpp` — i 2 test con SUCCEED() ora asseriscono
  valori reali (Barrier e TwoStagePipeline verificano output).

STATO FINALE: 753/753 test passano, 7 skip (richiedono modelli GGUF
reali o binary MCP non presenti). Nessun bug noto residuo.
