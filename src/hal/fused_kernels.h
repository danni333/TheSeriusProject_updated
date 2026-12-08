#pragma once

#ifdef SERIUS_USE_CUDA
#include <cuda_runtime.h>
#else
typedef void *cudaStream_t;
#endif

#include "device.h"

namespace serius {
namespace hal {

// Fused LayerNorm(x + residual)
// x: input tensor (also receives the result if in-place)
// residual: residual connection to be added
// gamma, beta: scale and shift parameters
// n: total elements in the hidden dimension (d_model)
// batch_seq: number of rows (batch_size * seq_len)
void fused_layernorm_residual(void *x, const void *residual, const void *gamma, const void *beta, size_t n,
                              size_t batch_seq, float eps, DType dtype, cudaStream_t stream = 0);

// Fused Masked Softmax for Attention
// scores: attention scores (batch, heads, seq_q, seq_k)
// mask: causal mask (optional, if nullptr no masking is applied)
// batch_heads: batch_size * n_heads
// seq_q, seq_k: sequence lengths
void fused_masked_softmax(void *x, const void *mask, size_t batch_heads, size_t seq_q, size_t seq_k, DType dtype,
                          float scale, cudaStream_t stream = 0);

// Chunked-prefill softmax: x is {batch_heads, seq_q, seq_k} where seq_k
// covers kv_offset cached positions plus seq_q new ones. Query row q_idx
// attends keys [0, kv_offset + q_idx]; kv_offset == 0 is plain causal.
void fused_masked_softmax_kv(void *x, size_t batch_heads, size_t seq_q, size_t seq_k, size_t kv_offset,
                             DType dtype, float scale, cudaStream_t stream = 0);

// Fused Bias + GELU activation
// x: input tensor (receives result in-place)
// bias: bias vector (size = hidden_dim, broadcasted across batch)
// n: total number of elements
// bias_size: size of the bias vector (hidden_dim)
void fused_bias_gelu(void *x, const void *bias, size_t n, size_t x_dim, DType dtype, cudaStream_t stream = nullptr);

// RMSNorm: out = (x / RMS(x)) * weight
void rmsnorm(void *out, const void *input, const void *weight, size_t n, size_t batch_seq, float eps, DType dtype,
             cudaStream_t stream = 0);

// SwiGLU: out = silu(x) * y
void swiglu(void *out, const void *x, const void *y, size_t n, DType dtype, cudaStream_t stream = 0);

/// In-place multiply by a scalar. Used to pre-scale Q by 1/sqrt(head_dim)
/// so attention scores stay within reduced-precision range.
void scale_inplace(void *data, size_t n, float s, DType dtype, cudaStream_t stream = nullptr);

/// RMSNorm with FP32 input and reduced-precision weight/output.
/// Used to keep the residual stream in FP32 while weights stay FP16/BF16.
void rmsnorm_mixed(void *out, const void *input, const void *weight, size_t n, size_t batch_seq, float eps,
                   DType out_dtype, cudaStream_t stream = nullptr);

/// Gather rows from a reduced-precision table into an FP32 output.
void gather_mixed(void *out, const void *table, const int *indices, size_t n, size_t dim, DType table_dtype,
                  DType out_dtype, cudaStream_t stream = nullptr);

/// out += other with FP32 accumulator and reduced-precision input.
void add_inplace_mixed(void *out, const void *other, size_t n, DType acc_dtype, DType in_dtype,
                       cudaStream_t stream = nullptr);

/// Fused residual-add + RMSNorm for the decode path: residual[i] += delta[i]
/// (FP32 accumulator, reduced-precision delta) then out = rmsnorm(residual) *
/// weight. Replaces add_inplace_mixed + rmsnorm_mixed with one launch.
/// `residual` is FP32 [batch_seq, n]; `weight` is [n] shared across rows.
void rmsnorm_residual_mixed(void *norm_out, void *residual, const void *delta, const void *weight, size_t n,
                            size_t batch_seq, float eps, DType delta_dtype, DType out_dtype,
                            cudaStream_t stream = nullptr);

/// GEMV for the M==1 decode path: y[1,N] = x[1,K] @ W[K,N] where W is the
/// row-major {in_features, out_features} projection weight. Streams W once.
void gemv_kn(void *x, const void *w, void *y, size_t K, size_t N, DType dtype, cudaStream_t stream = nullptr);

/// Split-K FP16 GEMV: accumulates into y_f32_acc (must be zeroed, N floats),
/// then the caller converts to the output dtype. For M==1 decode projections.
void gemv_kn_sk_f16(const void *x, const void *w, void *y_f32_acc, size_t K, size_t N, cudaStream_t stream = nullptr);

/// Quantized GEMV: y[row] = dot(x, dequant(W_row)) for GGUF Q4_0/Q4_1/Q8_0.
/// x is FP16 [in], w is packed QuantWeight bytes [out rows x row_bytes],
/// y_f32 is a zeroed FP32 [out] accumulator (caller converts/syncs).
/// qtype: 3=Q4_0, 4=Q4_1, 5=Q8_0 (quant::QuantType values).
void gemv_quant_f16(const void *x, const void *w, int qtype, size_t in, size_t out, void *y_f32,
                    cudaStream_t stream = nullptr);

/// Warp-per-row quantized GEMV: x must be FP32 [in] (pre-converted once per
/// projection input), y_f32 is FP32 [out] written directly (no zeroing needed).
/// Same qtype encoding as gemv_quant_f16. Much faster than the split-K variant
/// for large `out` (coalesced packed-weight reads, no atomics).
void gemv_quant_f32(const void *x_f32, const void *w, int qtype, size_t in, size_t out, void *y_f32,
                    cudaStream_t stream = nullptr);

/// Vectorized variant over QuantWeight::dev_bytes (repacked layout): per row,
/// block-major quant payload (16B vector loads), then fp16 d/m scale arrays.
/// kind/stride/qs/d_off/m_off come from the QuantWeight dev_* fields. Same
/// warp-per-row mapping; fastest path for Q4_0/Q4_1/Q8_0 decode.
/// `sx16` (required for kind 3/4, may be null for kind 5) holds per-16-element
/// sums of x: sx16[i] = sum(x[16i .. 16i+15]), length in/16. Used to fold the
/// Q4_0/Q4_1 affine terms into O(1) per-block corrections.
void gemv_quant_vec_f32(const void *x_f32, const void *sx16, const void *w, int kind, size_t in, size_t out, int stride,
                        int qs, int d_off, int m_off, void *y_f32, cudaStream_t stream = nullptr);

/// sx16[i] = sum(x[16i .. 16i+15]) for i < n16 (= in/16). One float4 x4 per
/// thread; used by gemv_quant_vec_f32 for Q4_0/Q4_1.
void block_sums16_f32(const void *x_f32, void *sx16, int n16, cudaStream_t stream = nullptr);

/// Fused-IO variant of gemv_quant_vec_f32: x is __half (converted in-register,
/// bit-identical results) and y is written directly as __half (y_f16=true) or
/// float. Eliminates the convert_dtype launches around each quantized
/// projection. `sx16` semantics identical to gemv_quant_vec_f32.
void gemv_quant_vec_f16io(const void *x_f16, const void *sx16, const void *w, int kind, size_t in, size_t out,
                          int stride, int qs, int d_off, int m_off, void *y, bool y_f16, cudaStream_t stream = nullptr);

/// sx16[i] = sum(float(x_f16[16i .. 16i+15])) — FP16 input variant of
/// block_sums16_f32.
void block_sums16_f16(const void *x_f16, void *sx16, int n16, cudaStream_t stream = nullptr);

/// Batched Mx1 variant of gemv_quant_vec_f16io for continuous batching:
/// x_f16 is [batch][in] FP16 rows, sx16 is [batch][in/16] FP32 (same layout
/// as block_sums16_f16 over the flattened buffer; required for kinds 3/4/6),
/// y is [batch][out] written as FP16 (y_f16) or FP32. `batch` must be in
/// [2,8]; weight bytes are loaded once and applied to all rows.
void gemv_quant_vec_h_batch(const void *x_f16, const void *sx16, const void *w, int kind, size_t in, size_t out,
                            int stride, int qs, int d_off, int m_off, int batch, void *y, bool y_f16,
                            cudaStream_t stream = nullptr);

/// Fused bias + RoPE (+ scale) over `m` (<=8) rows that may be strided:
/// row r starts at data + r*row_stride_elems, holds n_heads*head_dim elems,
/// and rotates at absolute position pos[r]. One launch for the whole batch
/// (grid = n_heads x m). Replaces per-slot add_row_bias + rope + scale.
void rope_bias_rows(void *data, size_t row_stride_elems, size_t head_dim, size_t n_heads, float base,
                    const void *bias, float scale, const int *pos, size_t m, DType dtype,
                    cudaStream_t stream = nullptr);

/// Fused K+V cache write for `m` (<=8) sequences in one launch. k_dst/v_dst
/// are each sequence's KV-cache base pointer, k_src/v_src its projected row
/// ([n_elems] elems each), pos[s] the absolute cache row. v_bias (optional)
/// is added column-wise to V during the write. FP16 only.
void kv_write_batch_f16(const void *const k_dst[8], const void *const v_dst[8], const void *const k_src[8],
                        const void *const v_src[8], const void *v_bias, const int *pos, size_t m, size_t n_elems,
                        cudaStream_t stream = nullptr);

/// Batched single-token GQA decode attention: one launch covers `m` (<=8)
/// sequences. q is [m, n_heads*head_dim] FP16 (pre-scaled), out same shape;
/// each sequence has its own K/V cache base and valid length pos[s] (<=4096).
void gqa_decode_attention_f16_batch(const void *q, const void *const K[8], const void *const V[8], const int *pos,
                                    size_t m, void *out, int n_heads, int n_kv, int head_dim, int kv_dim,
                                    int q_stride_elems, cudaStream_t stream = nullptr);

/// Fused QKV post-GEMM prep for the batched-prefill fused layout: `data` is a
/// {rows, hidden + 2*kv_dim} FP16 row-major buffer holding [Q | K | V] column
/// blocks (as produced by the fused qkv GEMM). One launch applies, in place:
///   Q cols [0, hidden):           += q_bias, RoPE at pos row+pos_begin, *= q_scale
///   K cols [hidden, +kv_dim):     += k_bias, RoPE at pos row+pos_begin
///   V cols [hidden+kv_dim, end):  += v_bias
/// Replaces add_row_bias x3 + rope x2 + scale_inplace (6 launches) with 2.
/// Bias pointers may be nullptr (skipped). FP16 only.
void qkv_prepare_f16(void *data, size_t rows, size_t hidden, size_t kv_dim, size_t n_heads, size_t n_kv_heads,
                     size_t head_dim, float base, int pos_begin, const void *q_bias, const void *k_bias,
                     const void *v_bias, float q_scale, cudaStream_t stream = nullptr);

/// Batched SwiGLU: gu is [rows, 2*inter] (gate cols then up cols), out is the
/// contiguous [rows, inter] activation consumed by the down projection.
void swiglu_rows(void *out, const void *gu, size_t rows, size_t inter, DType dtype, cudaStream_t stream = nullptr);

/// Dequantize a packed QuantWeight (dev_bytes repacked layout) into a dense
/// FP16 [out, in] row-major matrix, for batched (M>1) prefill GEMMs.
/// kind/stride/qs/d_off/m_off come from the QuantWeight dev_* fields.
/// kind: 3=Q4_0, 4=Q4_1, 5=Q8_0, 6=Q4_K (native superblock layout).
/// `w` may point at any row offset (e.g. gpu_data + v0*dev_stride) to
/// dequantize a row range; `out` is the number of rows written.
void dequant_qw_f16(const void *w, int kind, size_t in, size_t out, int stride, int qs, int d_off, int m_off,
                    void *out_f16, cudaStream_t stream = nullptr);

/// GPU top-k preselection over a FP32 logits row [vocab]. Returns up to `cap`
/// candidate (index, logit) pairs whose logit exceeds max_logit - window,
/// widening the window until at least `need` candidates are found (or `cap`
/// is hit). `count` receives the number of stored candidates; the true top-k
/// is guaranteed to be inside iff count >= need. idx/val are host arrays.
/// Returns false on CUDA error or if fewer than `need` candidates exist even
/// at the widest window — caller should fall back to CPU sampling.
int topk_logits_f32(const void *logits_gpu, int vocab, int need, int cap, int *idx_out, float *val_out,
                    cudaStream_t stream = nullptr);

/// One-shot GPU candidate selection: global max -> threshold collect ->
/// cooperative top-N compaction, all on device with a single host sync.
/// Returns the exact top-`max_out`-bounded raw logits (unordered, count in
/// [~640, ~1920] typically), or -1 when the cooperative path is unavailable
/// or the count can't be bounded — caller should fall back to
/// topk_logits_f32.
int gpu_topk_raw_candidates(const void *logits_gpu, int vocab, int cap, int max_out, int *idx_out, float *val_out,
                            cudaStream_t stream = nullptr);

/// Log-probability of token `id` for a device FP32 logits row [n]:
/// writes x[id] - logsumexp(x) to `out`. Two tiny kernels + one 12B D2H
/// (~0.1 ms), replacing a ~0.7 ms host expf pass per decode token.
/// Returns false on CUDA error or invalid arguments — callers should fall
/// back to a host computation.
bool logprob_row_f32(const void *logits_gpu, int n, int id, float *out, cudaStream_t stream = nullptr);

/// Device-side dtype conversion between FP32/FP16/BF16 (no host round-trip).
void convert_dtype(void *out, const void *in, size_t n, DType in_dtype, DType out_dtype, cudaStream_t stream = nullptr);

/// logits[s, v] = sum_h x[s, h] * w_t[v, h]. w_t must be [vocab, hidden] FP32
/// row-major (i.e. the transposed lm_head). Coalesced, ~memory-bound.
void logits_gemv_f32(const void *x, const void *w_t, void *out, size_t seq, size_t vocab, size_t hidden,
                     cudaStream_t stream = nullptr);

/// FP16 variant: x [seq,hidden] FP16, w [vocab,hidden] FP16 row-major,
/// out [seq,vocab] FP32. Capture-safe (plain kernel launches) — used by the
/// CUDA decode graph for dense FP16 lm_head weights.
void logits_gemv_f16(const void *x, const void *w, void *out, size_t seq, size_t vocab, size_t hidden,
                     cudaStream_t stream = nullptr);

// RoPE (Rotary Positional Embedding)
void rope(void *data, size_t head_dim, size_t seq_len, size_t n_heads, float base, int pos_offset, DType dtype,
          cudaStream_t stream = 0);

/// RoPE variant for CUDA Graph capture: pos_offset is read from device memory
/// (*pos_dev) instead of a kernel argument, so one captured graph works for
/// every decode position. Only seq_len==1 is supported (pos = *pos_dev).
void rope_devpos(void *data, size_t head_dim, size_t seq_len, size_t n_heads, float base, const int *pos_dev,
                 DType dtype, cudaStream_t stream = 0);

/// Fused bias + RoPE (+ optional uniform scale) for decode: applies
/// data[i] += bias[i] (bias may be nullptr), rotates, then multiplies by
/// `scale` (1.0 = disabled). Replaces add_row_bias + rope_devpos +
/// scale_inplace with a single launch. pos is read from *pos_dev.
void rope_bias_devpos(void *data, size_t head_dim, size_t seq_len, size_t n_heads, float base, const int *pos_dev,
                      const void *bias, float scale, DType dtype, cudaStream_t stream = 0);

/// Fused Q+K variant of rope_bias_devpos for single-token decode: one launch
/// covers both the Q projection (n_heads, q_bias, q_scale) and the K projection
/// (n_kv_heads, k_bias, k_scale). seq_len must be 1 (decode only).
void rope_bias_devpos_qk(void *q, void *k, size_t head_dim, size_t n_heads, size_t n_kv_heads, float base,
                         const int *pos_dev, const void *q_bias, const void *k_bias, float q_scale, float k_scale,
                         DType dtype, cudaStream_t stream = 0);

// Softmax (row-wise)
void softmax(void *x, size_t rows, size_t cols, DType dtype, cudaStream_t stream = nullptr);

// --- Utility Kernels ---

/// out += other (element-wise)
void add_inplace(void *out, const void *other, size_t n, DType dtype, cudaStream_t stream = nullptr);

/// out[r, c] += bias[c] for a [rows, cols] matrix (broadcast bias over rows)
void add_row_bias(void *out, const void *bias, size_t rows, size_t cols, DType dtype, cudaStream_t stream = nullptr);

/// out[i, :] = table[indices[i], :]
void gather(void *out, const void *table, const int *indices, size_t n, size_t dim, DType dtype,
            cudaStream_t stream = nullptr);

// Repeat KV: expands n_kv heads to n_heads (GQA)
// x: input tensor (batch_seq, n_kv, head_dim)
// out: output tensor (batch_seq, n_heads, head_dim)
void repeat_kv(void *out, const void *x, size_t batch_seq, size_t n_heads, size_t n_kv, size_t head_dim, DType dtype,
               cudaStream_t stream = 0);

/// Fused single-token GQA decode attention (FP16 only): one kernel replaces
/// repeat_kv + transposes + batched_matmul + softmax. q is [n_heads*head_dim]
/// pre-scaled by 1/sqrt(head_dim); K/V are [max_seq, kv_dim] cache rows;
/// out is [n_heads*head_dim]. pos = valid cache rows (must be <= 4096).
void gqa_decode_attention_f16(const void *q, const void *K, const void *V, void *out, int pos, int n_heads, int n_kv,
                              int head_dim, int kv_dim, cudaStream_t stream = 0);

/// Device-position variant for CUDA Graph capture: valid rows = (*pos_dev) + 1.
/// Shared memory is allocated for the maximum 4096 positions, so pos_dev must
/// never exceed 4095. All other arguments identical to gqa_decode_attention_f16.
void gqa_decode_attention_f16_devpos(const void *q, const void *K, const void *V, void *out, const int *pos_dev,
                                     int n_heads, int n_kv, int head_dim, int kv_dim, cudaStream_t stream = 0);

/// Copy src[0..nbytes) to dst_base + (*pos_dev) * row_stride_bytes.
/// Byte-granular; used to write the new K/V row into the cache at a
/// device-side position (CUDA Graph safe — no host-computed offset).
void kv_write_devpos(void *dst_base, const void *src, size_t nbytes, const int *pos_dev, size_t row_stride_bytes,
                     cudaStream_t stream = 0);

/// kv_write_devpos variant that also adds a per-column bias while copying:
/// dst[i] = src[i] + bias[i] (bias may be nullptr → plain copy). Used to fold
/// the V-projection bias into the KV-cache write.
void kv_write_bias_devpos(void *dst_base, const void *src, const void *bias, size_t n_elems, const int *pos_dev,
                          size_t row_stride_elems, DType dtype, cudaStream_t stream = 0);

/// Fused K+V cache write for single-token decode: one launch writes the new K
/// row (plain copy) and V row (copy + optional per-column bias) at *pos_dev.
/// k_dst/v_dst are the cache base pointers; k_src/v_src the projected rows
/// ([n_elems] each); row_stride_elems is the cache row stride in elements.
void kv_write_kv_devpos(void *k_dst, void *v_dst, const void *k_src, const void *v_src, const void *v_bias,
                        size_t n_elems, const int *pos_dev, size_t row_stride_elems, DType dtype,
                        cudaStream_t stream = 0);

/// Copy from src to dst with a layout transformation defined by src_strides and shape.
/// Used for GPU-native contiguous() and transpose() operations.
void copy_layout(void *dst, const void *src, const size_t *shape, const size_t *src_strides, size_t dims, DType dtype,
                 cudaStream_t stream = 0);

/// Row-wise FP16 concat: dst[r, c] picks from a/b/c column blocks.
/// dst is {rows, ca+cb+cc} row-major; srcs are {rows, ca|cb|cc} row-major.
/// `c` may be nullptr (2-source concat). Used to build fused QKV / gate|up
/// prefill weights once per model.
void concat_rows_f16(void *dst, const void *a, const void *b, const void *c, size_t rows, size_t ca, size_t cb,
                     size_t cc, cudaStream_t stream = 0);

/// Extract a column block from a row-major FP16 matrix into a contiguous
/// {rows, ncols} buffer: dst[r,c] = src[r*src_stride + col_off + c].
/// Used to split fused QKV / gate|up GEMM outputs without copy_layout's
/// per-call H2D metadata copies.
void extract_cols_f16(void *dst, const void *src, size_t rows, size_t src_stride, size_t col_off, size_t ncols,
                      cudaStream_t stream = 0);

}  // namespace hal
}  // namespace serius
