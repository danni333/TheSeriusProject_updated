#include <gtest/gtest.h>

#include <cmath>
#include <iostream>
#include <vector>
#include <chrono>

#include "attention/sparsity_mask.h"
#include "blas/blas.h"
#include "hal/device.h"
#include "tensor/tensor.h"

#ifdef SERIUS_USE_CUDA
#include "blas/matmul_cuda.h"
#endif

namespace serius {
namespace test {

namespace core = serius::core;
using core::Tensor;
namespace blas = core::blas;
namespace hal = serius::hal;

namespace {

hal::IBackend *require_cuda()
{
#ifdef SERIUS_USE_CUDA
    hal::IBackend *backend = hal::get_backend(hal::DeviceType::CUDA);
    if (backend == nullptr || !backend->is_available()) {
        return nullptr;
    }
    return backend;
#else
    return nullptr;
#endif
}

}  // namespace

TEST(CudaIntegrationTest, MatmulDispatchSmallAndLarge)
{
    // Small tensors to test fallback to CPU
    Tensor A_small({2, 2});
    Tensor B_small({2, 2});
    A_small.fill(1.0f);
    B_small.fill(2.0f);

    Tensor C_small({2, 2});
    blas::matmul(A_small, B_small, C_small);  // Should run on CPU
    C_small.syncToHost();
    for (size_t i = 0; i < C_small.size(); ++i) {
        EXPECT_FLOAT_EQ(C_small[i], 4.0f) << "CPU fallback wrong at " << i;
    }

    // Large tensor to force CUDA dispatch (if available)
    size_t dim = 512;
    Tensor A_large({dim, dim});
    Tensor B_large({dim, dim});
    A_large.fill(1.0f);
    B_large.fill(2.0f);

    Tensor C_large({dim, dim});
    blas::matmul(A_large, B_large, C_large);  // Should correctly dispatch to GPU if available and sync back

    // Check results
    C_large.syncToHost();
    const float *c_data = C_large.data();
    ASSERT_NE(c_data, nullptr);
    for (size_t i = 0; i < C_large.size(); ++i) {
        EXPECT_NEAR(c_data[i], 2.0f * static_cast<float>(dim), 1e-4f) << "index " << i;
    }
}

TEST(CudaIntegrationTest, StreamsParallelSpeedup)
{
#ifdef SERIUS_USE_CUDA
    hal::IBackend *backend = require_cuda();
    if (backend == nullptr) {
        GTEST_SKIP() << "CUDA backend not available";
    }

    size_t dim = 2048;  // Large enough to see parallel benefits
    Tensor A1({dim, dim}); Tensor B1({dim, dim}); Tensor C1({dim, dim});
    Tensor A2({dim, dim}); Tensor B2({dim, dim}); Tensor C2({dim, dim});

    A1.fill(1.0f); B1.fill(1.0f);
    A2.fill(1.0f); B2.fill(1.0f);

    // Pre-sync to device to isolate kernel execution time
    A1.syncToDevice(); B1.syncToDevice(); C1.syncToDevice();
    A2.syncToDevice(); B2.syncToDevice(); C2.syncToDevice();

    // Warmup
    blas::matmul(A1, B1, C1);
    backend->sync_stream(nullptr);

    void *s1 = backend->create_stream();
    void *s2 = backend->create_stream();
    ASSERT_NE(s1, nullptr);
    ASSERT_NE(s2, nullptr);
    ASSERT_NE(s1, s2);

    // 1. Sequential Timing
    auto start_seq = std::chrono::high_resolution_clock::now();
    blas::matmul(A1, B1, C1, s1);
    backend->sync_stream(s1);
    blas::matmul(A2, B2, C2, s2);
    backend->sync_stream(s2);
    auto end_seq = std::chrono::high_resolution_clock::now();
    double seq_ms = std::chrono::duration<double, std::milli>(end_seq - start_seq).count();

    // 2. Parallel Timing
    auto start_par = std::chrono::high_resolution_clock::now();
    blas::matmul(A1, B1, C1, s1);
    blas::matmul(A2, B2, C2, s2);
    backend->sync_stream(s1);
    backend->sync_stream(s2);
    auto end_par = std::chrono::high_resolution_clock::now();
    double par_ms = std::chrono::duration<double, std::milli>(end_par - start_par).count();

    std::cout << "Sequential duration: " << seq_ms << " ms\n";
    std::cout << "Parallel duration:   " << par_ms << " ms\n";

    double speedup = seq_ms / par_ms;
    std::cout << "Stream speedup:      " << speedup << "x\n";

    // Verify results on EVERY element, not just [0]: a stream race or wrong
    // buffer binding would show up away from the corner.
    C1.syncToHost();
    C2.syncToHost();
    for (size_t i = 0; i < C1.size(); ++i) {
        EXPECT_NEAR(C1[i], static_cast<float>(dim), 1e-3f) << "C1 index " << i;
        EXPECT_NEAR(C2[i], static_cast<float>(dim), 1e-3f) << "C2 index " << i;
    }

    backend->destroy_stream(s1);
    backend->destroy_stream(s2);

    // Parallelism must not be *slower* than sequential by a wide margin;
    // on single-engine GPUs it can be ~1x, so only flag real regressions.
    EXPECT_GT(speedup, 0.5) << "parallel streams much slower than sequential (" << speedup << "x)";
#else
    GTEST_SKIP() << "SERIUS_USE_CUDA not defined";
#endif
}

#ifdef SERIUS_USE_CUDA
TEST(CudaIntegrationTest, BlockSparseAttentionMatchesReference)
{
    hal::IBackend *backend = require_cuda();
    if (backend == nullptr) {
        GTEST_SKIP() << "CUDA backend not available";
    }

    namespace attn = serius::attention;
    const size_t seq = 8, d = 8, bs = 4;

    Tensor Q({seq, d}), K({seq, d}), V({seq, d});
    for (size_t i = 0; i < seq; ++i) {
        for (size_t j = 0; j < d; ++j) {
            const float v = static_cast<float>((i * 31 + j * 17) % 23) * 0.05f - 0.5f;
            Q.set_item(i, j, v);
            K.set_item(i, j, static_cast<float>((i * 13 + j * 7) % 19) * 0.05f - 0.4f);
            V.set_item(i, j, static_cast<float>((i * 5 + j * 11) % 17) * 0.05f - 0.3f);
        }
    }

    // CPU reference: causal masked softmax attention restricted to active
    // blocks (same semantics as the kernel: mask AND k <= q).
    auto reference = [&](const Tensor &mask) {
        Tensor ref({seq, d});
        const float scale = 1.0f / std::sqrt(static_cast<float>(d));
        const size_t nb = seq / bs;
        for (size_t q = 0; q < seq; ++q) {
            std::vector<float> scores(seq, -1e30f);
            float m = -1e30f;
            for (size_t k = 0; k <= q; ++k) {
                const bool active = mask.item((q / bs) * nb + (k / bs)) > 0.5f;
                if (!active) continue;
                float dot = 0.f;
                for (size_t j = 0; j < d; ++j) dot += Q.item(q, j) * K.item(k, j);
                scores[k] = dot * scale;
                m = std::max(m, scores[k]);
            }
            float l = 0.f;
            for (size_t k = 0; k <= q; ++k) {
                if (scores[k] <= -1e29f) continue;
                scores[k] = std::exp(scores[k] - m);
                l += scores[k];
            }
            for (size_t j = 0; j < d; ++j) {
                float acc = 0.f;
                for (size_t k = 0; k <= q; ++k) {
                    if (scores[k] <= -1e29f) continue;
                    acc += scores[k] * V.item(k, j);
                }
                ref.set_item(q, j, l > 0.f ? acc / l : 0.f);
            }
        }
        return ref;
    };

    auto check = [&](const Tensor &mask, const char *name) {
        Tensor out = attn::block_sparse_attention_cuda(Q, K, V, mask, bs, 0);
        Tensor ref = reference(mask);
        out.syncToHost();
        double max_err = 0.0;
        for (size_t i = 0; i < out.size(); ++i) {
            max_err = std::max(max_err, static_cast<double>(std::abs(out[i] - ref[i])));
        }
        std::cout << name << " max abs err: " << max_err << "\n";
        EXPECT_LT(max_err, 1e-4) << name << " mismatch vs reference";
    };

    // 1. Full causal mask.
    check(attn::causal_block_mask(seq / bs), "causal");

    // 2. Sliding-window mask (each block attends only to itself): exercises
    //    skipped blocks and the causal guard inside active blocks.
    Tensor local({2, 2});
    local.fill(0.0f);
    local.set_item(0, 0, 1.0f);
    local.set_item(1, 1, 1.0f);
    check(local, "local-window");

    // 3. Sparse custom mask: q-block 1 attends only to k-block 0 (all keys
    //    are in the past, so causality does not interfere).
    Tensor past_only({2, 2});
    past_only.fill(0.0f);
    past_only.set_item(0, 0, 1.0f);
    past_only.set_item(1, 0, 1.0f);
    check(past_only, "past-only");
}
#endif  // SERIUS_USE_CUDA

}  // namespace test
}  // namespace serius
