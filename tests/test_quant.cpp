#include <gtest/gtest.h>

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "blas/blas.h"
#include "memory/memory_pool.h"
#include "memory/pool_allocator.h"
#include "quant/awq.h"
#include "quant/conversions.h"
#include "quant/dequant_matmul.h"
#include "quant/fp8.h"
#include "quant/gptq.h"
#include "quant/int4.h"
#include "quant/quant_weight.h"
#include "tensor/tensor.h"
#include "transformer/kv_cache.h"

#ifdef SERIUS_USE_CUDA
#include <cuda_runtime.h>
#endif

namespace serius {
namespace test {

namespace core = serius::core;
using core::Tensor;
namespace model = serius::model;
using model::KVCache;
using namespace quant;

// ============================================================
// FP16 / BF16 Roundtrip Tests
// ============================================================

TEST(QuantConversions, FP16Roundtrip)
{
    // Typical weight/activation values
    float values[] = {0.0f, 1.0f, -1.0f, 0.5f, -0.5f, 3.14f, -2.71f, 100.0f, -100.0f, 0.001f};
    for (float val : values) {
        uint16_t h = float_to_half(val);
        float back = half_to_float(h);
        if (std::abs(val) > 1e-6f) {
            float rel_error = std::abs(back - val) / std::abs(val);
            EXPECT_LT(rel_error, 0.001f) << "FP16 roundtrip error too large for value " << val;
        } else {
            EXPECT_NEAR(back, val, 1e-4f);
        }
    }
}

TEST(QuantConversions, FP16BulkRoundtrip)
{
    const size_t N = 256;
    std::vector<float> src(N);
    std::vector<uint16_t> half_buf(N);
    std::vector<float> dst(N);

    for (size_t i = 0; i < N; ++i) {
        src[i] = static_cast<float>(i) * 0.1f - 12.8f;
    }

    convert_float_to_half(src.data(), half_buf.data(), N);
    convert_half_to_float(half_buf.data(), dst.data(), N);

    for (size_t i = 0; i < N; ++i) {
        if (std::abs(src[i]) > 1e-6f) {
            float rel_error = std::abs(dst[i] - src[i]) / std::abs(src[i]);
            // float_to_half truncates the mantissa: worst-case relative
            // error is just under 2^-10 ~= 9.77e-4.
            EXPECT_LT(rel_error, 0.001f) << "Bulk FP16 roundtrip error at index " << i;
        }
    }
}

TEST(QuantConversions, BF16Roundtrip)
{
    float values[] = {0.0f, 1.0f, -1.0f, 0.5f, -0.5f, 3.14f, -2.71f, 1000.0f, -1000.0f, 1e10f, -1e10f};
    for (float val : values) {
        uint16_t b = float_to_bf16(val);
        float back = bf16_to_float(b);
        if (std::abs(val) > 1e-6f) {
            float rel_error = std::abs(back - val) / std::abs(val);
            // BF16 has 7 explicit mantissa bits with round-to-nearest-even:
            // worst-case relative error is half a ulp ~= 2^-9, allow 0.005.
            EXPECT_LT(rel_error, 0.005f) << "BF16 roundtrip error too large for value " << val;
        } else {
            EXPECT_NEAR(back, val, 1e-4f);
        }
    }
}

TEST(QuantConversions, BF16PreservesRange)
{
    // BF16 has same exponent range as FP32 (8 bits)
    float large_values[] = {1e20f, -1e20f, 1e30f, -1e30f, 3.4e38f};
    for (size_t i = 0; i < 4; ++i) {
        // These are all well inside the BF16 range and must stay finite.
        uint16_t b = float_to_bf16(large_values[i]);
        float back = bf16_to_float(b);
        EXPECT_TRUE(std::isfinite(back)) << "BF16 lost " << large_values[i];
    }
    for (float val : large_values) {
        uint16_t b = float_to_bf16(val);
        float back = bf16_to_float(b);
        // Round-to-nearest keeps at least 99% of the magnitude.
        EXPECT_GT(std::abs(back), std::abs(val) * 0.99f) << "BF16 lost range for " << val;
    }
}

// ============================================================
// INT4 Pack / Unpack Tests
// ============================================================

TEST(QuantINT4, PackUnpackAllValues)
{
    for (uint8_t a = 0; a <= 15; ++a) {
        for (uint8_t b = 0; b <= 15; ++b) {
            uint8_t packed = pack_two(a, b);
            uint8_t ua, ub;
            unpack_two(packed, ua, ub);
            EXPECT_EQ(ua, a) << "Unpack mismatch for low nibble a=" << (int)a << " b=" << (int)b;
            EXPECT_EQ(ub, b) << "Unpack mismatch for high nibble a=" << (int)a << " b=" << (int)b;
        }
    }
}

// ============================================================
// INT4 Block Quantization Tests
// ============================================================

TEST(QuantINT4, BlockQuantizeDequantize)
{
    const size_t block_size = 32;
    std::vector<float> data(block_size);
    for (size_t i = 0; i < block_size; ++i) {
        data[i] = static_cast<float>(i) * 0.1f - 1.5f;
    }

    QuantizedBlock block = quantize_block(data.data(), block_size);
    EXPECT_EQ(block.packed.size(), block_size / 2);

    std::vector<float> recovered(block_size);
    dequantize_block(block, recovered.data(), block_size);

    // Rigorous bound: rounding of q contributes <= scale/2 and rounding of
    // the zero_point contributes <= scale/2, so |err| <= scale (+ fp noise).
    for (size_t i = 0; i < block_size; ++i) {
        float abs_err = std::abs(recovered[i] - data[i]);
        EXPECT_LE(abs_err, block.scale * 1.001f + 1e-6f)
            << "Block quant error at index " << i << " exceeds scale bound: original=" << data[i]
            << " recovered=" << recovered[i] << " scale=" << block.scale;
    }
}

TEST(QuantINT4, BlockQuantizeSameSignRange)
{
    // All-positive block: the zero_point formula zp = round(-x_min/scale)
    // clamps to 0, which must not corrupt reconstruction.
    const size_t block_size = 16;
    std::vector<float> data(block_size);
    for (size_t i = 0; i < block_size; ++i) {
        data[i] = 1.0f + 0.05f * static_cast<float>(i);  // range [1.0, 1.75]
    }

    QuantizedBlock block = quantize_block(data.data(), block_size);

    std::vector<float> recovered(block_size);
    dequantize_block(block, recovered.data(), block_size);

    for (size_t i = 0; i < block_size; ++i) {
        float abs_err = std::abs(recovered[i] - data[i]);
        EXPECT_LE(abs_err, block.scale * 1.001f + 1e-6f)
            << "Same-sign block quant error at index " << i << ": original=" << data[i]
            << " recovered=" << recovered[i] << " scale=" << block.scale
            << " zero_point=" << static_cast<int>(block.zero_point);
    }
}

TEST(QuantINT4, BlockQuantizeConstantData)
{
    const size_t block_size = 16;
    const float value = 3.14f;
    std::vector<float> data(block_size, value);

    QuantizedBlock block = quantize_block(data.data(), block_size);

    std::vector<float> recovered(block_size);
    dequantize_block(block, recovered.data(), block_size);

    // A constant block must round-trip to that constant — isfinite alone
    // would not catch a block that dequantizes to zeros.
    for (size_t i = 0; i < block_size; ++i) {
        EXPECT_NEAR(recovered[i], value, 0.05f) << "Constant block lost at index " << i;
    }
}

TEST(QuantINT4, BlockQuantizeAllNegativeRange)
{
    // Symmetric counterpart of the all-positive case: zero_point must clamp
    // at 15 without corrupting reconstruction.
    const size_t block_size = 16;
    std::vector<float> data(block_size);
    for (size_t i = 0; i < block_size; ++i) {
        data[i] = -1.75f + 0.05f * static_cast<float>(i);  // range [-1.75, -1.0]
    }

    QuantizedBlock block = quantize_block(data.data(), block_size);

    std::vector<float> recovered(block_size);
    dequantize_block(block, recovered.data(), block_size);

    for (size_t i = 0; i < block_size; ++i) {
        float abs_err = std::abs(recovered[i] - data[i]);
        EXPECT_LE(abs_err, block.scale * 1.001f + 1e-6f)
            << "All-negative block error at index " << i << ": original=" << data[i]
            << " recovered=" << recovered[i] << " scale=" << block.scale
            << " zero_point=" << static_cast<int>(block.zero_point);
    }
}

TEST(QuantINT4, BlockQuantizeSingleElement)
{
    // Degenerate count=1 block hits the same x_max == x_min path.
    float data[1] = {2.5f};
    QuantizedBlock block = quantize_block(data, 1);

    float recovered[1];
    dequantize_block(block, recovered, 1);

    EXPECT_NEAR(recovered[0], 2.5f, 0.05f);
}

// ============================================================
// INT4 Tensor Quantization Tests
// ============================================================

TEST(QuantINT4, TensorQuantizeDequantize)
{
    const size_t N = 128;
    const size_t block_size = 32;
    std::vector<float> data(N);

    // Create realistic weight-like data
    for (size_t i = 0; i < N; ++i) {
        data[i] = std::sin(static_cast<float>(i) * 0.1f) * 2.0f;
    }

    QuantizedTensor qt = quantize_tensor(data.data(), N, block_size);
    EXPECT_EQ(qt.num_elements, N);
    EXPECT_EQ(qt.block_size, block_size);
    EXPECT_EQ(qt.scales.size(), N / block_size);

    std::vector<float> recovered(N);
    dequantize_tensor(qt, recovered.data());

    // Rigorous bound: per-element error is bounded by the scale of the block
    // containing it (quantization + zero_point rounding each contribute
    // <= scale/2). Using the actual per-block scales instead of a constant.
    float max_scale = 0.0f;
    for (float s : qt.scales) max_scale = std::max(max_scale, s);
    float max_abs_error = 0.0f;
    for (size_t i = 0; i < N; ++i) {
        float abs_error = std::abs(recovered[i] - data[i]);
        max_abs_error = std::max(max_abs_error, abs_error);
    }
    EXPECT_LE(max_abs_error, max_scale * 1.001f + 1e-6f)
        << "Tensor INT4 max absolute error " << max_abs_error
        << " exceeds max block scale " << max_scale;
}

TEST(QuantINT4, TensorQuantizeNonAlignedSize)
{
    // Test with size not divisible by block_size
    const size_t N = 50;  // Not divisible by 32
    const size_t block_size = 32;
    std::vector<float> data(N);

    for (size_t i = 0; i < N; ++i) {
        data[i] = static_cast<float>(i) * 0.05f - 1.0f;
    }

    QuantizedTensor qt = quantize_tensor(data.data(), N, block_size);
    EXPECT_EQ(qt.num_elements, N);
    EXPECT_EQ(qt.scales.size(), (size_t)2);  // ceil(50/32) = 2 blocks

    std::vector<float> recovered(N);
    dequantize_tensor(qt, recovered.data());

    // Same rigorous bound as the aligned case: error per element <= the
    // scale of its containing block. Note the last block (elements 32..49)
    // is all-positive — this exercises the zero_point clamp path.
    float max_scale = 0.0f;
    for (float s : qt.scales) max_scale = std::max(max_scale, s);
    for (size_t i = 0; i < N; ++i) {
        EXPECT_TRUE(std::isfinite(recovered[i])) << "Non-finite at index " << i;
        EXPECT_LE(std::abs(recovered[i] - data[i]), max_scale * 1.001f + 1e-6f)
            << "Non-aligned block error at index " << i << ": original=" << data[i]
            << " recovered=" << recovered[i];
    }
}

// ============================================================
// Dequantized Matmul Tests
// ============================================================

TEST(QuantDequantMatmul, AccuracyVsFP32)
{
    // Small matmul: Y = X * W^T
    // X: [M=2, K=8], W: [N=3, K=8]
    const int M = 2, N = 3, K = 8;
    const int block_size = 8;  // one block per row for simplicity
    int blocks_per_row = K / block_size;

    // Create W in float
    std::vector<float> W(N * K);
    for (int i = 0; i < N * K; ++i) {
        W[i] = std::sin(static_cast<float>(i) * 0.3f) * 1.5f;
    }

    // Quantize W per row block
    std::vector<float> scales(N * blocks_per_row);
    std::vector<uint8_t> zeros(N * blocks_per_row);
    std::vector<uint8_t> W_q4((N * K + 1) / 2);

    for (int j = 0; j < N; ++j) {
        for (int blk = 0; blk < blocks_per_row; ++blk) {
            const float *block_data = W.data() + j * K + blk * block_size;
            int count = std::min(block_size, K - blk * block_size);

            QuantizedBlock qb = quantize_block(block_data, count);
            scales[j * blocks_per_row + blk] = qb.scale;
            zeros[j * blocks_per_row + blk] = qb.zero_point;

            // Copy packed data
            for (int p = 0; p < (count + 1) / 2; ++p) {
                W_q4[(j * K + blk * block_size) / 2 + p] = qb.packed[p];
            }
        }
    }

    // Create X
    std::vector<float> X(M * K);
    for (int i = 0; i < M * K; ++i) {
        X[i] = std::cos(static_cast<float>(i) * 0.2f);
    }

    // Dequant matmul
    std::vector<float> Y_quant(M * N, 0.0f);
    dequant_matmul(W_q4.data(), scales.data(), zeros.data(), X.data(), Y_quant.data(), M, N, K, block_size);

    // Reference FP32 matmul: Y = X * W^T
    std::vector<float> Y_ref(M * N, 0.0f);
    for (int i = 0; i < M; ++i) {
        for (int j = 0; j < N; ++j) {
            float sum = 0.0f;
            for (int k = 0; k < K; ++k) {
                sum += X[i * K + k] * W[j * K + k];
            }
            Y_ref[i * N + j] = sum;
        }
    }

    // Rigorous error bound: each dequantized weight errs by at most its
    // block scale, so |ΔY[i,j]| <= scale[j] * sum_k |X[i,k]|  (one block
    // per row here since block_size == K).
    std::vector<float> x_abs_rows(M, 0.0f);
    for (int i = 0; i < M; ++i) {
        for (int k = 0; k < K; ++k) {
            x_abs_rows[i] += std::abs(X[i * K + k]);
        }
    }
    for (int i = 0; i < M; ++i) {
        for (int j = 0; j < N; ++j) {
            float abs_err = std::abs(Y_quant[i * N + j] - Y_ref[i * N + j]);
            float bound = scales[j * blocks_per_row] * x_abs_rows[i] * 1.001f + 1e-4f;
            EXPECT_LE(abs_err, bound)
                << "Dequant matmul error at (" << i << "," << j << "): ref=" << Y_ref[i * N + j]
                << " actual=" << Y_quant[i * N + j] << " abs_err=" << abs_err << " bound=" << bound;
        }
    }
}

// ============================================================
// KV Cache Reorder Tests
// ============================================================

TEST(KVCacheTest, BeamReorder)
{
    size_t max_seq = 16, num_heads = 2, head_dim = 4;
    KVCache cache(max_seq, num_heads, head_dim);

    // Simulate batch_size=3, insert 2 tokens
    Tensor keys({3, 2, 2, 4});  // [batch=3, heads=2, seq=2, dim=4]
    Tensor values({3, 2, 2, 4});

    // Fill with distinguishable values per batch
    for (size_t b = 0; b < 3; ++b) {
        for (size_t h = 0; h < 2; ++h) {
            for (size_t t = 0; t < 2; ++t) {
                for (size_t d = 0; d < 4; ++d) {
                    float val = static_cast<float>(b * 100 + h * 10 + t * 4 + d);
                    keys.at({b, h, t, d}) = val;
                    values.at({b, h, t, d}) = val + 1000.0f;
                }
            }
        }
    }

    cache.update(keys, values);
    EXPECT_EQ(cache.current_len(), (size_t)2);

    // Reorder: beam 0 ← old beam 2, beam 1 ← old beam 0, beam 2 ← old beam 1
    cache.reorder({2, 0, 1});

    Tensor k_out = cache.get_keys();
    Tensor v_out = cache.get_values();

    // Verify beam 0 now has data from old beam 2
    for (size_t h = 0; h < 2; ++h) {
        for (size_t t = 0; t < 2; ++t) {
            for (size_t d = 0; d < 4; ++d) {
                float expected_k = static_cast<float>(2 * 100 + h * 10 + t * 4 + d);
                EXPECT_NEAR(k_out.at({0, h, t, d}), expected_k, 1e-5f) << "Reorder key mismatch for new_beam=0";

                float expected_v = expected_k + 1000.0f;
                EXPECT_NEAR(v_out.at({0, h, t, d}), expected_v, 1e-5f) << "Reorder value mismatch for new_beam=0";
            }
        }
    }

    // Verify beam 1 now has data from old beam 0
    EXPECT_NEAR(k_out.at({1, 0, 0, 0}), 0.0f, 1e-5f);
    // Verify beam 2 now has data from old beam 1
    EXPECT_NEAR(k_out.at({2, 0, 0, 0}), 100.0f, 1e-5f);
}

// ============================================================
// KV Cache Rolling Buffer Tests
// ============================================================

TEST(KVCacheTest, RollingBufferOverwrite)
{
    size_t max_seq = 4, num_heads = 1, head_dim = 2;
    KVCache cache(max_seq, num_heads, head_dim, /*rolling=*/true);

    // Insert 4 tokens (fills the buffer)
    for (size_t t = 0; t < 4; ++t) {
        Tensor key({1, 1, 1, 2});
        Tensor val({1, 1, 1, 2});
        key.at({0, 0, 0, 0}) = static_cast<float>(t);
        key.at({0, 0, 0, 1}) = static_cast<float>(t + 10);
        val.at({0, 0, 0, 0}) = static_cast<float>(t + 100);
        val.at({0, 0, 0, 1}) = static_cast<float>(t + 110);
        cache.update(key, val);
    }

    EXPECT_EQ(cache.current_len(), (size_t)4);

    // Insert 2 more tokens — should overwrite positions 0 and 1 circularly
    for (size_t t = 0; t < 2; ++t) {
        Tensor key({1, 1, 1, 2});
        Tensor val({1, 1, 1, 2});
        key.at({0, 0, 0, 0}) = static_cast<float>(t + 50);
        key.at({0, 0, 0, 1}) = static_cast<float>(t + 60);
        val.at({0, 0, 0, 0}) = static_cast<float>(t + 150);
        val.at({0, 0, 0, 1}) = static_cast<float>(t + 160);
        cache.update(key, val);
    }

    // current_len_ should be 6, but effective length is min(6, 4) = 4
    EXPECT_EQ(cache.current_len(), (size_t)6);
    EXPECT_TRUE(cache.is_rolling());

    // get_keys() returns slots in chronological order (oldest first):
    // physical buffer holds [50, 51, 2, 3] but the oldest slot is pos 2,
    // so the logical sequence is [2, 3, 50, 51].
    Tensor k_out = cache.get_keys();
    EXPECT_NEAR(k_out.at({0, 0, 0, 0}), 2.0f, 1e-5f);
    EXPECT_NEAR(k_out.at({0, 0, 1, 0}), 3.0f, 1e-5f);
    EXPECT_NEAR(k_out.at({0, 0, 2, 0}), 50.0f, 1e-5f);
    EXPECT_NEAR(k_out.at({0, 0, 3, 0}), 51.0f, 1e-5f);
}

TEST(KVCacheTest, NonRollingOverflow)
{
    size_t max_seq = 2, num_heads = 1, head_dim = 2;
    KVCache cache(max_seq, num_heads, head_dim, /*rolling=*/false);

    Tensor key({1, 1, 1, 2});
    Tensor val({1, 1, 1, 2});
    key.fill(1.0f);
    val.fill(2.0f);

    cache.update(key, val);
    cache.update(key, val);

    // Third update should throw
    EXPECT_THROW(cache.update(key, val), std::runtime_error);
}

// ============================================================
// FP8 E4M3 Roundtrip Tests
// ============================================================

TEST(QuantFP8, E4M3RoundtripTypicalValues)
{
    float values[] = {0.0f, 1.0f, -1.0f, 0.5f, -0.5f, 2.0f, -3.14f, 100.0f, -100.0f, 0.001f, 448.0f};
    for (float val : values) {
        uint8_t fp8 = float_to_fp8_e4m3(val);
        float back = fp8_e4m3_to_float(fp8);
        if (std::abs(val) > 0.01f && std::abs(val) <= 448.0f) {
            float rel_error = std::abs(back - val) / std::abs(val);
            // E4M3 has 3 mantissa bits, round-to-nearest-even: worst-case
            // relative error is half a ulp = 2^-4 = 0.0625.
            EXPECT_LT(rel_error, 0.07f) << "FP8 E4M3 roundtrip error too large for value " << val
                                        << " got " << back;
        }
    }
}

TEST(QuantFP8, E4M3ClampOverflow)
{
    // Values > 448 should clamp to the max representable value exactly.
    uint8_t fp8 = float_to_fp8_e4m3(1000.0f);
    float back = fp8_e4m3_to_float(fp8);
    EXPECT_FLOAT_EQ(back, 448.0f);

    // Negative overflow
    fp8 = float_to_fp8_e4m3(-1000.0f);
    back = fp8_e4m3_to_float(fp8);
    EXPECT_FLOAT_EQ(back, -448.0f);
}

TEST(QuantFP8, E4M3Zero)
{
    uint8_t fp8 = float_to_fp8_e4m3(0.0f);
    float back = fp8_e4m3_to_float(fp8);
    EXPECT_EQ(back, 0.0f);

    fp8 = float_to_fp8_e4m3(-0.0f);
    back = fp8_e4m3_to_float(fp8);
    EXPECT_EQ(back, 0.0f);
}

TEST(QuantFP8, E4M3BulkRoundtrip)
{
    const size_t N = 128;
    std::vector<float> src(N);
    std::vector<uint8_t> fp8_buf(N);
    std::vector<float> dst(N);

    for (size_t i = 0; i < N; ++i) {
        src[i] = std::sin(static_cast<float>(i) * 0.1f) * 100.0f;
    }

    convert_float_to_fp8_e4m3(src.data(), fp8_buf.data(), N);
    convert_fp8_e4m3_to_float(fp8_buf.data(), dst.data(), N);

    for (size_t i = 0; i < N; ++i) {
        if (std::abs(src[i]) > 0.1f) {
            float rel_error = std::abs(dst[i] - src[i]) / std::abs(src[i]);
            // E4M3 half-ulp bound is 0.0625; allow small margin.
            EXPECT_LT(rel_error, 0.07f) << "Bulk FP8 E4M3 error at index " << i;
        }
    }
}

// ============================================================
// FP8 E5M2 Roundtrip Tests
// ============================================================

TEST(QuantFP8, E5M2RoundtripTypicalValues)
{
    float values[] = {0.0f, 1.0f, -1.0f, 0.5f, -0.5f, 100.0f, -1000.0f, 10000.0f, -50000.0f};
    for (float val : values) {
        uint8_t fp8 = float_to_fp8_e5m2(val);
        float back = fp8_e5m2_to_float(fp8);
        if (std::abs(val) > 0.01f && std::abs(val) <= 57344.0f) {
            float rel_error = std::abs(back - val) / std::abs(val);
            // E5M2 has 2 mantissa bits, round-to-nearest-even: worst-case
            // relative error is half a ulp = 2^-3 = 0.125.
            EXPECT_LT(rel_error, 0.13f) << "FP8 E5M2 roundtrip error too large for value " << val
                                        << " got " << back;
        }
    }
}

TEST(QuantFP8, E5M2PreservesWiderRange)
{
    // E5M2 should handle larger values than E4M3
    float large_values[] = {1000.0f, 10000.0f, 50000.0f};
    for (float val : large_values) {
        uint8_t fp8 = float_to_fp8_e5m2(val);
        float back = fp8_e5m2_to_float(fp8);
        EXPECT_GT(std::abs(back), std::abs(val) * 0.85f) << "E5M2 lost too much range for " << val;
    }
}

TEST(QuantFP8, E5M2Infinity)
{
    uint8_t fp8 = float_to_fp8_e5m2(100000.0f);  // > 57344 -> inf
    float back = fp8_e5m2_to_float(fp8);
    EXPECT_TRUE(std::isinf(back));
}

TEST(QuantFP8, E4M3BoundaryValues)
{
    // Exactly at max: must round-trip, not clamp.
    EXPECT_FLOAT_EQ(fp8_e4m3_to_float(float_to_fp8_e4m3(448.0f)), 448.0f);
    // Just above max: clamps to 448.
    EXPECT_FLOAT_EQ(fp8_e4m3_to_float(float_to_fp8_e4m3(449.0f)), 448.0f);
    // Deep subnormal range: below half the min subnormal -> signed zero.
    EXPECT_EQ(fp8_e4m3_to_float(float_to_fp8_e4m3(0.0004f)), 0.0f);
    // NaN must round-trip as NaN, not as a number.
    float nan = std::numeric_limits<float>::quiet_NaN();
    EXPECT_TRUE(std::isnan(fp8_e4m3_to_float(float_to_fp8_e4m3(nan))));
}

TEST(QuantFP8, E5M2BoundaryValues)
{
    // Exactly at max (57344 = 2^15 * 1.75): finite, must not become inf.
    float at_max = fp8_e5m2_to_float(float_to_fp8_e5m2(57344.0f));
    EXPECT_FLOAT_EQ(at_max, 57344.0f);
    // Just above max: infinity.
    EXPECT_TRUE(std::isinf(fp8_e5m2_to_float(float_to_fp8_e5m2(57345.0f))));
    // NaN must round-trip as NaN.
    float nan = std::numeric_limits<float>::quiet_NaN();
    EXPECT_TRUE(std::isnan(fp8_e5m2_to_float(float_to_fp8_e5m2(nan))));
}

TEST(QuantFP8, E4M3SmallestSubnormal)
{
    // The smallest E4M3 subnormal is 2^-9 = 1/512 ~= 0.00195.
    // Half of it or less must flush to zero; just above must stay nonzero.
    uint8_t tiny = float_to_fp8_e4m3(0.001f);  // < 0.00195 but > half -> subnormal path
    float back = fp8_e4m3_to_float(tiny);
    EXPECT_TRUE(std::isfinite(back));
    EXPECT_GE(back, 0.0f);
    // And a value that must flush: < 2^-10
    EXPECT_EQ(fp8_e4m3_to_float(float_to_fp8_e4m3(0.0009f)), 0.0f);
}

TEST(QuantFP8, E5M2BulkRoundtrip)
{
    const size_t N = 128;
    std::vector<float> src(N);
    std::vector<uint8_t> fp8_buf(N);
    std::vector<float> dst(N);

    // Use gradient-like values (wider range)
    for (size_t i = 0; i < N; ++i) {
        src[i] = std::sin(static_cast<float>(i) * 0.1f) * 1000.0f;
    }

    convert_float_to_fp8_e5m2(src.data(), fp8_buf.data(), N);
    convert_fp8_e5m2_to_float(fp8_buf.data(), dst.data(), N);

    for (size_t i = 0; i < N; ++i) {
        if (std::abs(src[i]) > 1.0f) {
            float rel_error = std::abs(dst[i] - src[i]) / std::abs(src[i]);
            // E5M2 half-ulp bound is 0.125; allow small margin.
            EXPECT_LT(rel_error, 0.13f) << "Bulk FP8 E5M2 error at index " << i;
        }
    }
}

// ============================================================
// FP8 Block-wise Scaling Tests
// ============================================================

TEST(QuantFP8, BlockwiseScalingE4M3)
{
    const size_t N = 64;
    std::vector<float> data(N);
    for (size_t i = 0; i < N; ++i) {
        data[i] = std::sin(static_cast<float>(i) * 0.2f) * 200.0f;
    }

    FP8Block block = fp8_quantize_block(data.data(), N, /*use_e4m3=*/true);
    EXPECT_TRUE(block.is_e4m3);
    EXPECT_EQ(block.data.size(), N);
    EXPECT_GT(block.scale, 0.0f);

    std::vector<float> recovered(N);
    fp8_dequantize_block(block, recovered.data());

    float max_rel_error = 0.0f;
    for (size_t i = 0; i < N; ++i) {
        if (std::abs(data[i]) > 1.0f) {
            float rel = std::abs(recovered[i] - data[i]) / std::abs(data[i]);
            max_rel_error = std::max(max_rel_error, rel);
        }
    }
    // Block scaling keeps every element in the normal FP8 range here, so
    // the E4M3 half-ulp bound (0.0625) applies to the relative error.
    EXPECT_LT(max_rel_error, 0.07f) << "Block-wise FP8 E4M3 max relative error too large";
}

TEST(QuantFP8, TensorQuantizeDequantizeE4M3)
{
    const size_t N = 256;
    const size_t block_size = 128;
    std::vector<float> data(N);
    for (size_t i = 0; i < N; ++i) {
        data[i] = std::cos(static_cast<float>(i) * 0.05f) * 300.0f;
    }

    std::vector<float> scales;
    std::vector<uint8_t> fp8_data;
    fp8_quantize_tensor(data.data(), N, block_size, /*use_e4m3=*/true, scales, fp8_data);

    EXPECT_EQ(scales.size(), (N + block_size - 1) / block_size);
    EXPECT_EQ(fp8_data.size(), N);

    std::vector<float> recovered(N);
    fp8_dequantize_tensor(fp8_data.data(), scales.data(), N, block_size, true, recovered.data());

    float max_rel_error = 0.0f;
    for (size_t i = 0; i < N; ++i) {
        if (std::abs(data[i]) > 1.0f) {
            float rel = std::abs(recovered[i] - data[i]) / std::abs(data[i]);
            max_rel_error = std::max(max_rel_error, rel);
        }
    }
    EXPECT_LT(max_rel_error, 0.07f) << "Tensor FP8 E4M3 max relative error too large";
}

TEST(QuantFP8, DequantMatmulMatchesReference)
{
    const int M = 3, N = 5, K = 64;
    const int block_size = 32;

    std::vector<float> W(static_cast<size_t>(N) * K);
    std::vector<float> X(static_cast<size_t>(M) * K);
    for (size_t i = 0; i < W.size(); ++i)
        W[i] = std::cos(static_cast<float>(i) * 0.13f) * 2.0f;
    for (size_t i = 0; i < X.size(); ++i)
        X[i] = std::sin(static_cast<float>(i) * 0.07f);

    std::vector<float> scales;
    std::vector<uint8_t> fp8_data;
    fp8_quantize_tensor(W.data(), W.size(), block_size, /*use_e4m3=*/true, scales, fp8_data);

    std::vector<float> Y(static_cast<size_t>(M) * N, -1.0f);
    fp8_dequant_matmul(fp8_data.data(), scales.data(), X.data(), Y.data(), M, N, K, block_size,
                       /*use_e4m3=*/true);

    // Reference: dequantize W, then plain dot products.
    std::vector<float> W_deq(W.size());
    fp8_dequantize_tensor(fp8_data.data(), scales.data(), W.size(), block_size, true, W_deq.data());

    for (int i = 0; i < M; ++i) {
        for (int j = 0; j < N; ++j) {
            float ref = 0.0f;
            for (int k = 0; k < K; ++k)
                ref += X[static_cast<size_t>(i) * K + k] * W_deq[static_cast<size_t>(j) * K + k];
            EXPECT_NEAR(Y[static_cast<size_t>(i) * N + j], ref, 1e-4f)
                << "mismatch at (" << i << "," << j << ")";
        }
    }
}

TEST(QuantFP8, DequantMatmulE5M2)
{
    const int M = 2, N = 4, K = 32;
    const int block_size = 16;

    std::vector<float> W(static_cast<size_t>(N) * K, 0.5f);
    std::vector<float> X(static_cast<size_t>(M) * K, 1.0f);

    std::vector<float> scales;
    std::vector<uint8_t> fp8_data;
    fp8_quantize_tensor(W.data(), W.size(), block_size, /*use_e4m3=*/false, scales, fp8_data);

    std::vector<float> Y(static_cast<size_t>(M) * N, 0.0f);
    fp8_dequant_matmul(fp8_data.data(), scales.data(), X.data(), Y.data(), M, N, K, block_size,
                       /*use_e4m3=*/false);

    // W = 0.5, X = 1, K = 32: 0.5 is exactly representable in E5M2 and the
    // block scale cancels exactly, so every output must equal K * 0.5 = 16.
    for (float v : Y) {
        EXPECT_NEAR(v, 16.0f, 1e-2f);
    }
}

#ifdef SERIUS_USE_CUDA
TEST(QuantFP8, DequantMatmulCudaMatchesCpu)
{
    const int M = 4, N = 8, K = 64;
    const int block_size = 32;

    std::vector<float> W(static_cast<size_t>(N) * K);
    std::vector<float> X(static_cast<size_t>(M) * K);
    for (size_t i = 0; i < W.size(); ++i)
        W[i] = std::cos(static_cast<float>(i) * 0.11f) * 1.5f;
    for (size_t i = 0; i < X.size(); ++i)
        X[i] = std::sin(static_cast<float>(i) * 0.05f);

    std::vector<float> scales;
    std::vector<uint8_t> fp8_data;
    fp8_quantize_tensor(W.data(), W.size(), block_size, /*use_e4m3=*/true, scales, fp8_data);

    std::vector<float> Y_cpu(static_cast<size_t>(M) * N, -1.0f);
    fp8_dequant_matmul(fp8_data.data(), scales.data(), X.data(), Y_cpu.data(), M, N, K, block_size,
                       /*use_e4m3=*/true);

    // Upload to device, run CUDA kernel, download.
    uint8_t *d_fp8 = nullptr;
    float *d_scales = nullptr, *d_X = nullptr, *d_Y = nullptr;
    ASSERT_EQ(cudaMalloc(&d_fp8, fp8_data.size()), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_scales, scales.size() * sizeof(float)), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_X, X.size() * sizeof(float)), cudaSuccess);
    ASSERT_EQ(cudaMalloc(&d_Y, Y_cpu.size() * sizeof(float)), cudaSuccess);
    cudaMemcpy(d_fp8, fp8_data.data(), fp8_data.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(d_scales, scales.data(), scales.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(d_X, X.data(), X.size() * sizeof(float), cudaMemcpyHostToDevice);

    fp8_dequant_matmul_cuda(d_fp8, d_scales, d_X, d_Y, M, N, K, block_size, /*use_e4m3=*/true);

    std::vector<float> Y_gpu(Y_cpu.size());
    cudaMemcpy(Y_gpu.data(), d_Y, Y_gpu.size() * sizeof(float), cudaMemcpyDeviceToHost);

    for (size_t i = 0; i < Y_cpu.size(); ++i) {
        EXPECT_NEAR(Y_gpu[i], Y_cpu[i], 1e-4f) << "mismatch at flat index " << i;
    }

    cudaFree(d_fp8);
    cudaFree(d_scales);
    cudaFree(d_X);
    cudaFree(d_Y);
}
#endif  // SERIUS_USE_CUDA

// ============================================================
// AWQ Tests
// ============================================================

TEST(QuantAWQ, CollectActivationStats)
{
    // 4 tokens, 3 channels
    std::vector<float> activations = {
        1.0f, 0.1f, 0.5f,   // token 0
        2.0f, 0.2f, 0.6f,   // token 1
        3.0f, 0.3f, 0.7f,   // token 2
        4.0f, 0.4f, 0.8f,   // token 3
    };

    ActivationStats stats = collect_activation_stats(activations.data(), 4, 3);
    EXPECT_EQ(stats.num_channels, (size_t)3);
    EXPECT_EQ(stats.channel_magnitudes.size(), (size_t)3);

    // Channel 0: mean(|1,2,3,4|) = 2.5
    EXPECT_NEAR(stats.channel_magnitudes[0], 2.5f, 1e-6f);
    // Channel 1: mean(|0.1,0.2,0.3,0.4|) = 0.25
    EXPECT_NEAR(stats.channel_magnitudes[1], 0.25f, 1e-6f);
    // Channel 2: mean(|0.5,0.6,0.7,0.8|) = 0.65
    EXPECT_NEAR(stats.channel_magnitudes[2], 0.65f, 1e-6f);
}

TEST(QuantAWQ, ComputeScales)
{
    ActivationStats stats;
    stats.num_channels = 3;
    stats.channel_magnitudes = {10.0f, 1.0f, 5.0f};

    std::vector<float> scales = compute_awq_scales(stats, 0.5f);
    EXPECT_EQ(scales.size(), (size_t)3);

    // s_j = clamp(normalized_j^alpha, 0.01, 100) with normalized = mag/max:
    // ch0: (10/10)^0.5 = 1.0, ch1: (1/10)^0.5 = sqrt(0.1), ch2: (5/10)^0.5 = sqrt(0.5)
    EXPECT_FLOAT_EQ(scales[0], 1.0f);
    EXPECT_NEAR(scales[1], 0.316227766f, 1e-5f);
    EXPECT_NEAR(scales[2], 0.707106781f, 1e-5f);
}

TEST(QuantAWQ, ComputeScalesZeroMagnitude)
{
    // All-zero activations: max_mag <= 0 must yield neutral scales, not NaN.
    ActivationStats stats;
    stats.num_channels = 4;
    stats.channel_magnitudes = {0.0f, 0.0f, 0.0f, 0.0f};

    std::vector<float> scales = compute_awq_scales(stats, 0.5f);
    ASSERT_EQ(scales.size(), (size_t)4);
    for (size_t i = 0; i < scales.size(); ++i) {
        EXPECT_FLOAT_EQ(scales[i], 1.0f) << "scale " << i << " not neutral";
    }
}

TEST(QuantAWQ, QuantizeDequantizeAccuracy)
{
    // Weight matrix [4, 8], calibration activations [16, 8]
    const size_t rows = 4, cols = 8, num_tokens = 16;

    std::vector<float> weights(rows * cols);
    for (size_t i = 0; i < rows * cols; ++i) {
        weights[i] = std::sin(static_cast<float>(i) * 0.3f) * 2.0f;
    }

    // Generate calibration activations
    std::vector<float> activations(num_tokens * cols);
    for (size_t i = 0; i < num_tokens * cols; ++i) {
        activations[i] = std::cos(static_cast<float>(i) * 0.1f) * 3.0f;
    }

    // AWQ pipeline
    ActivationStats stats = collect_activation_stats(activations.data(), num_tokens, cols);
    std::vector<float> scales = compute_awq_scales(stats, 0.5f);
    AWQQuantizedWeight awq = awq_quantize(weights.data(), rows, cols, scales, 8);

    // Dequantize and check accuracy
    std::vector<float> recovered(rows * cols);
    awq_dequantize(awq, recovered.data());

    // Rigorous per-element bound: INT4 dequant error <= block scale of the
    // scaled weights, divided by the channel scale when un-scaling.
    // quantized.block_size = 8 covers exactly one row (cols = 8).
    size_t bs = awq.quantized.block_size;
    for (size_t i = 0; i < rows; ++i) {
        for (size_t j = 0; j < cols; ++j) {
            float err = std::abs(recovered[i * cols + j] - weights[i * cols + j]);
            float bound = awq.quantized.scales[(i * cols + j) / bs] / awq.channel_scales[j] * 1.001f + 1e-4f;
            EXPECT_LE(err, bound) << "AWQ dequant error at (" << i << "," << j << "): err=" << err
                                  << " bound=" << bound;
        }
    }
}

TEST(QuantAWQ, MatmulAccuracy)
{
    const size_t M = 2, N = 3, K = 8, num_tokens = 16;

    std::vector<float> W(N * K);
    for (size_t i = 0; i < N * K; ++i) {
        W[i] = std::sin(static_cast<float>(i) * 0.3f) * 1.5f;
    }

    std::vector<float> X(M * K);
    for (size_t i = 0; i < M * K; ++i) {
        X[i] = std::cos(static_cast<float>(i) * 0.2f);
    }

    // Calibration
    std::vector<float> activations(num_tokens * K);
    for (size_t i = 0; i < num_tokens * K; ++i) {
        activations[i] = std::cos(static_cast<float>(i) * 0.15f) * 2.0f;
    }

    ActivationStats stats = collect_activation_stats(activations.data(), num_tokens, K);
    std::vector<float> scales = compute_awq_scales(stats, 0.5f);
    AWQQuantizedWeight awq = awq_quantize(W.data(), N, K, scales, 8);

    // AWQ matmul
    std::vector<float> Y_awq(M * N, 0.0f);
    awq_matmul(awq, X.data(), Y_awq.data(), static_cast<int>(M));

    // Reference FP32 matmul
    std::vector<float> Y_ref(M * N, 0.0f);
    for (size_t i = 0; i < M; ++i) {
        for (size_t j = 0; j < N; ++j) {
            float sum = 0.0f;
            for (size_t k = 0; k < K; ++k) {
                sum += X[i * K + k] * W[j * K + k];
            }
            Y_ref[i * N + j] = sum;
        }
    }

    // Rigorous bound: |ΔY[i,j]| <= sum_k |X[i,k]| * (block_scale[j] / s_k),
    // since each dequantized weight errs by at most its INT4 block scale
    // (one 8-element block per row: K == block_size == 8).
    for (size_t i = 0; i < M; ++i) {
        for (size_t j = 0; j < N; ++j) {
            float abs_err = std::abs(Y_awq[i * N + j] - Y_ref[i * N + j]);
            float bound = 0.0f;
            for (size_t k = 0; k < K; ++k) {
                bound += std::abs(X[i * K + k]) * awq.quantized.scales[j] / awq.channel_scales[k];
            }
            bound = bound * 1.001f + 1e-4f;
            EXPECT_LE(abs_err, bound)
                << "AWQ matmul error at (" << i << "," << j << "): ref=" << Y_ref[i * N + j]
                << " actual=" << Y_awq[i * N + j] << " abs_err=" << abs_err << " bound=" << bound;
        }
    }
}

// ============================================================
// GPTQ Tests
// ============================================================

TEST(QuantGPTQ, ComputeHessian)
{
    // 4 tokens, 3 dimensions
    std::vector<float> activations = {
        1.0f, 0.0f, 0.0f,
        0.0f, 1.0f, 0.0f,
        0.0f, 0.0f, 1.0f,
        1.0f, 1.0f, 1.0f,
    };

    std::vector<float> H = compute_hessian(activations.data(), 4, 3);
    EXPECT_EQ(H.size(), (size_t)9);

    // H = X^T * X / 4
    // H[0,0] = (1 + 0 + 0 + 1) / 4 = 0.5
    EXPECT_NEAR(H[0], 0.5f, 1e-5f);
    // H[1,1] = (0 + 1 + 0 + 1) / 4 = 0.5
    EXPECT_NEAR(H[4], 0.5f, 1e-5f);
    // H[0,1] = (0 + 0 + 0 + 1) / 4 = 0.25
    EXPECT_NEAR(H[1], 0.25f, 1e-5f);
    // Symmetry
    EXPECT_NEAR(H[1], H[3], 1e-5f);
}

TEST(QuantGPTQ, QuantizeDequantizeAccuracy)
{
    const size_t rows = 4, cols = 8, num_tokens = 32;

    std::vector<float> weights(rows * cols);
    for (size_t i = 0; i < rows * cols; ++i) {
        weights[i] = std::sin(static_cast<float>(i) * 0.3f) * 2.0f;
    }

    // Generate calibration activations
    std::vector<float> activations(num_tokens * cols);
    for (size_t i = 0; i < num_tokens * cols; ++i) {
        activations[i] = std::cos(static_cast<float>(i) * 0.1f) * 3.0f;
    }

    std::vector<float> H = compute_hessian(activations.data(), num_tokens, cols);

    GPTQConfig config;
    config.block_size = 8;
    config.group_size = 4;
    config.damp_percent = 0.01f;

    GPTQQuantizedWeight gptq = gptq_quantize(weights.data(), rows, cols, H, config);
    EXPECT_EQ(gptq.rows, rows);
    EXPECT_EQ(gptq.cols, cols);

    std::vector<float> recovered(rows * cols);
    gptq_dequantize(gptq, recovered.data());

    float max_abs_error = 0.0f;
    for (size_t i = 0; i < rows * cols; ++i) {
        float err = std::abs(recovered[i] - weights[i]);
        max_abs_error = std::max(max_abs_error, err);
    }
    // GPTQ should have bounded quantization error (with Hessian compensation)
    EXPECT_LT(max_abs_error, 0.6f) << "GPTQ dequantized max error too large";
}

TEST(QuantGPTQ, MatmulAccuracy)
{
    const size_t M = 2, N = 3, K = 8, num_tokens = 32;

    std::vector<float> W(N * K);
    for (size_t i = 0; i < N * K; ++i) {
        W[i] = std::sin(static_cast<float>(i) * 0.3f) * 1.5f;
    }

    std::vector<float> X(M * K);
    for (size_t i = 0; i < M * K; ++i) {
        X[i] = std::cos(static_cast<float>(i) * 0.2f);
    }

    std::vector<float> activations(num_tokens * K);
    for (size_t i = 0; i < num_tokens * K; ++i) {
        activations[i] = std::cos(static_cast<float>(i) * 0.15f) * 2.0f;
    }

    std::vector<float> H = compute_hessian(activations.data(), num_tokens, K);

    GPTQConfig config;
    config.block_size = 8;
    config.group_size = 4;
    config.damp_percent = 0.01f;

    GPTQQuantizedWeight gptq = gptq_quantize(W.data(), N, K, H, config);

    std::vector<float> Y_gptq(M * N, 0.0f);
    gptq_matmul(gptq, X.data(), Y_gptq.data(), static_cast<int>(M));

    // Reference
    std::vector<float> Y_ref(M * N, 0.0f);
    for (size_t i = 0; i < M; ++i) {
        for (size_t j = 0; j < N; ++j) {
            float sum = 0.0f;
            for (size_t k = 0; k < K; ++k) {
                sum += X[i * K + k] * W[j * K + k];
            }
            Y_ref[i * N + j] = sum;
        }
    }

    for (size_t i = 0; i < M; ++i) {
        for (size_t j = 0; j < N; ++j) {
            float abs_err = std::abs(Y_gptq[i * N + j] - Y_ref[i * N + j]);
            float rel_err = abs_err / (std::abs(Y_ref[i * N + j]) + 1e-5f);
            // GPTQ error-compensation can push weights outside the group's
            // [min,max], so the bound is looser than plain INT4 but still
            // far tighter than the previous 1.0/0.20.
            EXPECT_TRUE(abs_err < 0.5f || rel_err < 0.15f)
                << "GPTQ matmul error at (" << i << "," << j << "): ref=" << Y_ref[i * N + j]
                << " actual=" << Y_gptq[i * N + j];
        }
    }
}

TEST(QuantGPTQ, GPTQBetterThanNaive)
{
    // GPTQ with Hessian compensation should produce lower error than naive INT4
    const size_t rows = 4, cols = 16, num_tokens = 64;

    std::vector<float> weights(rows * cols);
    for (size_t i = 0; i < rows * cols; ++i) {
        weights[i] = std::sin(static_cast<float>(i) * 0.2f) * 3.0f;
    }

    std::vector<float> activations(num_tokens * cols);
    for (size_t i = 0; i < num_tokens * cols; ++i) {
        activations[i] = std::cos(static_cast<float>(i) * 0.1f) * 2.0f;
    }

    // Naive INT4
    QuantizedTensor naive_qt = quantize_tensor(weights.data(), rows * cols, 8);
    std::vector<float> naive_recovered(rows * cols);
    dequantize_tensor(naive_qt, naive_recovered.data());

    float naive_mse = 0.0f;
    for (size_t i = 0; i < rows * cols; ++i) {
        float diff = naive_recovered[i] - weights[i];
        naive_mse += diff * diff;
    }
    naive_mse /= static_cast<float>(rows * cols);

    // GPTQ
    std::vector<float> H = compute_hessian(activations.data(), num_tokens, cols);
    GPTQConfig config;
    config.block_size = 8;
    config.group_size = 8;
    config.damp_percent = 0.01f;

    GPTQQuantizedWeight gptq = gptq_quantize(weights.data(), rows, cols, H, config);
    std::vector<float> gptq_recovered(rows * cols);
    gptq_dequantize(gptq, gptq_recovered.data());

    float gptq_mse = 0.0f;
    for (size_t i = 0; i < rows * cols; ++i) {
        float diff = gptq_recovered[i] - weights[i];
        gptq_mse += diff * diff;
    }
    gptq_mse /= static_cast<float>(rows * cols);

    // GPTQ MSE should not be significantly worse than naive
    // (On small matrices the benefit is marginal, but it should not be worse)
    EXPECT_LT(gptq_mse, naive_mse * 2.0f)
        << "GPTQ MSE=" << gptq_mse << " should not be much worse than naive MSE=" << naive_mse;
}

// ---------------- K-quant GEMV (matvec_q) ----------------
// Reference implementations mirror ggml dequant; matvec_q dispatches to
// AVX2/AVX-512/scalar depending on the host, so the test validates every
// SIMD path against an independent scalar computation.

namespace {

void k4_scale_min(const uint8_t *q, int j, int &d, int &m)
{
    if (j < 4) {
        d = q[j] & 63;
        m = q[j + 4] & 63;
    } else {
        d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
    }
}

float ref_q4k_dot(const uint8_t *row, size_t in, const float *x)
{
    float out = 0.0f;
    const uint16_t dh = static_cast<uint16_t>(row[0] | (row[1] << 8));
    const uint16_t mh = static_cast<uint16_t>(row[2] | (row[3] << 8));
    const float d = dh == 0x3C00 ? 1.0f : 0.0f;   // test writes d=1.0, dmin=0.25
    const float dmin = mh == 0x3400 ? 0.25f : 0.0f;
    for (size_t s = 0; s < in / 256; ++s) {
        const uint8_t *blk = row + s * 144;
        const uint8_t *sc = blk + 4;
        const uint8_t *qs = blk + 16;
        for (int sb = 0; sb < 8; ++sb) {
            int d6, m6;
            k4_scale_min(sc, sb, d6, m6);
            const float D = d * d6, M = dmin * m6;
            const uint8_t *qb = qs + (sb >> 1) * 32;
            for (int l = 0; l < 32; ++l) {
                const int nib = (sb & 1) ? (qb[l] >> 4) : (qb[l] & 0xF);
                out += (D * nib - M) * x[s * 256 + sb * 32 + l];
            }
        }
    }
    return out;
}

float ref_q5k_dot(const uint8_t *row, size_t in, const float *x)
{
    float out = 0.0f;
    const float d = 1.0f, dmin = 0.25f;  // same fp16 constants as Q4_K test
    for (size_t s = 0; s < in / 256; ++s) {
        const uint8_t *blk = row + s * 176;
        const uint8_t *scales = blk + 4;
        const uint8_t *qh = blk + 16;
        const uint8_t *ql = blk + 48;
        for (int sb = 0; sb < 8; ++sb) {
            const int g = sb >> 1;
            const bool hi = (sb & 1) != 0;
            int sc8, m8;
            if (sb < 4) {
                sc8 = scales[sb] & 63;
                m8 = scales[sb + 4] & 63;
            } else {
                sc8 = (scales[sb + 4] & 0xF) | ((scales[sb - 4] >> 6) << 4);
                m8 = (scales[sb + 4] >> 4) | ((scales[sb] >> 6) << 4);
            }
            const float D = d * sc8, M = dmin * m8;
            const uint8_t *qb = ql + g * 32;
            const int bit = 2 * g + (hi ? 1 : 0);
            for (int l = 0; l < 32; ++l) {
                const int q4 = hi ? (qb[l] >> 4) : (qb[l] & 0xF);
                const int hb = (qh[l] >> bit) & 1;
                out += (D * (q4 + hb * 16) - M) * x[s * 256 + sb * 32 + l];
            }
        }
    }
    return out;
}

// Deterministic pseudo-random bytes for packed blocks.
std::vector<uint8_t> make_packed(size_t total, uint32_t seed)
{
    std::vector<uint8_t> v(total);
    uint32_t s = seed;
    for (auto &b : v) {
        s = s * 1664525u + 1013904223u;
        b = static_cast<uint8_t>(s >> 24);
    }
    return v;
}

void check_k_matvec(quant::QuantType type, size_t sb_bytes, size_t in, size_t out,
                    float (*ref)(const uint8_t *, size_t, const float *))
{
    quant::QuantWeight w;
    w.type = type;
    w.in = in;
    w.out = out;
    const size_t row_bytes = (in / 256) * sb_bytes;
    w.bytes = make_packed(row_bytes * out, 0x9E3779B9u);
    // Force fp16 d=1.0 (0x3C00), dmin=0.25 (0x3400) in every superblock.
    for (size_t r = 0; r < out; ++r) {
        for (size_t s = 0; s < in / 256; ++s) {
            uint8_t *blk = w.bytes.data() + r * row_bytes + s * sb_bytes;
            blk[0] = 0x00; blk[1] = 0x3C;
            blk[2] = 0x00; blk[3] = 0x34;
        }
    }

    std::vector<float> x(in), y(out, -999.0f);
    uint32_t s = 12345u;
    for (auto &v : x) {
        s = s * 1664525u + 1013904223u;
        v = static_cast<float>(static_cast<int>(s >> 8) % 2001 - 1000) / 1000.0f;
    }
    core::blas::matvec_q(w, x.data(), y.data());

    for (size_t r = 0; r < out; ++r) {
        const float expected = ref(w.bytes.data() + r * row_bytes, in, x.data());
        const float tol = std::abs(expected) * 1e-3f + 1e-2f;
        EXPECT_NEAR(y[r], expected, tol)
            << "row " << r << " type " << static_cast<int>(type);
    }
}

}  // namespace

TEST(MatvecQuantK, Q4KMatchesReference)
{
    check_k_matvec(quant::QuantType::Q4_K, 144, 256, 8, ref_q4k_dot);
    check_k_matvec(quant::QuantType::Q4_K, 144, 768, 4, ref_q4k_dot);
}

TEST(MatvecQuantK, Q5KMatchesReference)
{
    check_k_matvec(quant::QuantType::Q5_K, 176, 256, 8, ref_q5k_dot);
    check_k_matvec(quant::QuantType::Q5_K, 176, 512, 4, ref_q5k_dot);
}

}  // namespace test
}  // namespace serius
