#include <gtest/gtest.h>

#include <cmath>

#include "tensor/tensor.h"
#include "transformer/positional.h"

using namespace serius;
using namespace serius::model;
using namespace serius::core;

TEST(RoPE, RelativePositionEncoding)
{
    // RoPE should preserve relative position information:
    // dot(RoPE(q, pos_m), RoPE(k, pos_n)) should depend only on (m - n)
    size_t d_head = 64;
    size_t seq_len = 8;

    Tensor q({seq_len, d_head});
    Tensor k({seq_len, d_head});

    // Initialize with same values for all positions
    for (size_t i = 0; i < seq_len; ++i) {
        for (size_t j = 0; j < d_head; ++j) {
            q.at(i, j) = 1.0f;
            k.at(i, j) = 1.0f;
        }
    }

    // Apply RoPE
    apply_rope(q, k, d_head, 10000.0f, 0);

    // Check that dot products for same relative positions are identical
    // (since q and k have identical initial values)
    auto dot = [&](size_t m, size_t n) -> float {
        float sum = 0.0f;
        for (size_t i = 0; i < d_head; ++i) {
            sum += q.at(m, i) * k.at(n, i);
        }
        return sum;
    };

    // pos 2 vs pos 0 (delta=2) should equal pos 5 vs pos 3 (delta=2)
    float dot_2_0 = dot(2, 0);
    float dot_5_3 = dot(5, 3);
    EXPECT_NEAR(dot_2_0, dot_5_3, 1e-5f);

    // pos 0 vs pos 0 (delta=0) should equal pos 7 vs pos 7 (delta=0)
    float dot_0_0 = dot(0, 0);
    float dot_7_7 = dot(7, 7);
    EXPECT_NEAR(dot_0_0, dot_7_7, 1e-5f);
}

TEST(RoPE, NTKEffectiveBase)
{
    // NTK-aware scaling should increase the base when extending context
    size_t d_head = 64;
    size_t train_ctx = 4096;
    size_t target_ctx = 8192;

    float base_original = 10000.0f;
    float base_scaled = compute_rope_base(base_original, d_head, train_ctx, target_ctx);

    // Scaled base should be larger than original
    EXPECT_GT(base_scaled, base_original);

    // For d_head = 64, the formula gives a specific multiplier
    float expected_multiplier = std::pow(
        static_cast<float>(target_ctx) / train_ctx,
        static_cast<float>(d_head) / (d_head - 2));
    float expected_base = base_original * expected_multiplier;
    EXPECT_NEAR(base_scaled, expected_base, 1e-3f);
}

TEST(RoPE, PositionOffset)
{
    // Position offset must shift the rotation: rope(x, pos_offset + i) with
    // offset=O must equal rope(x, pos=i) with offset=0 evaluated at row O+i.
    // Use identical input vectors at every position so only the position
    // rotation differs.
    size_t d_head = 32;
    size_t seq_len = 4;
    size_t offset = 10;
    size_t long_len = seq_len + offset;

    Tensor q_off({seq_len, d_head});
    Tensor k_off({seq_len, d_head});
    Tensor q_long({long_len, d_head});
    Tensor k_long({long_len, d_head});

    for (size_t i = 0; i < seq_len; ++i) {
        for (size_t j = 0; j < d_head; ++j) {
            float val = static_cast<float>(j + 1);
            q_off.at(i, j) = val;
            k_off.at(i, j) = val;
        }
    }
    for (size_t i = 0; i < long_len; ++i) {
        for (size_t j = 0; j < d_head; ++j) {
            float val = static_cast<float>(j + 1);
            q_long.at(i, j) = val;
            k_long.at(i, j) = val;
        }
    }

    apply_rope(q_off, k_off, d_head, 10000.0f, offset);
    apply_rope(q_long, k_long, d_head, 10000.0f, 0);

    // Row i of the offset tensor (absolute position offset+i) must match
    // row offset+i of the long tensor (absolute position offset+i).
    for (size_t i = 0; i < seq_len; ++i) {
        for (size_t j = 0; j < d_head; ++j) {
            EXPECT_NEAR(q_off.at(i, j), q_long.at(offset + i, j), 1e-5f)
                << "q mismatch at local row " << i << " dim " << j;
            EXPECT_NEAR(k_off.at(i, j), k_long.at(offset + i, j), 1e-5f)
                << "k mismatch at local row " << i << " dim " << j;
        }
    }

    // Sanity: the offset must actually change the result vs positions 0..3.
    bool differs = false;
    for (size_t i = 0; i < seq_len && !differs; ++i) {
        for (size_t j = 0; j < d_head; ++j) {
            if (std::abs(q_off.at(i, j) - q_long.at(i, j)) > 1e-5f) {
                differs = true;
                break;
            }
        }
    }
    EXPECT_TRUE(differs) << "Position offset had no effect";
}

TEST(RoPE, ZeroPositionIsIdentity)
{
    // At absolute position 0, theta = 0 -> cos = 1, sin = 0, so RoPE must
    // leave row 0 of q and k bit-for-bit unchanged.
    size_t d_head = 32;
    size_t seq_len = 3;

    Tensor q({seq_len, d_head});
    Tensor k({seq_len, d_head});
    for (size_t i = 0; i < seq_len; ++i) {
        for (size_t j = 0; j < d_head; ++j) {
            q.at(i, j) = static_cast<float>(i * 100 + j);
            k.at(i, j) = static_cast<float>(j - i);
        }
    }
    Tensor q_orig = q.copy();
    Tensor k_orig = k.copy();

    apply_rope(q, k, d_head, 10000.0f, 0);

    for (size_t j = 0; j < d_head; ++j) {
        EXPECT_FLOAT_EQ(q.at(0, j), q_orig.at(0, j)) << "q changed at pos 0, dim " << j;
        EXPECT_FLOAT_EQ(k.at(0, j), k_orig.at(0, j)) << "k changed at pos 0, dim " << j;
    }
    // And at least one later row must actually have rotated.
    bool rotated = false;
    for (size_t j = 0; j < d_head && !rotated; ++j) {
        rotated = std::abs(q.at(1, j) - q_orig.at(1, j)) > 1e-6f;
    }
    EXPECT_TRUE(rotated) << "RoPE had no effect at position 1";
}

TEST(RoPE, TrainingContextZero)
{
    // When training_ctx = 0, should use original base
    size_t d_head = 64;
    float base = compute_rope_base(10000.0f, d_head, 0, 0);
    EXPECT_FLOAT_EQ(base, 10000.0f);
}
