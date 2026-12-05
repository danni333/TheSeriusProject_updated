#include <gtest/gtest.h>

#include <cmath>
#include <limits>

#include "autograd/engine.h"
#include "tensor/tensor.h"
#include "transformer/attention.h"
#include "transformer/block.h"
#include "transformer/ffn.h"
#include "transformer/layernorm.h"
#include "transformer/model.h"
#include "transformer/positional.h"

namespace serius {
namespace test {

namespace core = serius::core;
using core::Tensor;
using core::autograd::Node;
namespace autograd = core::autograd;
using namespace model;

// ===== LayerNorm Tests =====

TEST(TransformerTest, LayerNormStats)
{
    LayerNorm ln(64);
    Tensor input({4, 64});
    input.rand();

    autograd::Node input_node(input, false);
    autograd::Node *output_node = ln.forward(&input_node);
    Tensor output = output_node->data;

    // Check that each row has mean ≈ 0 and variance ≈ 1
    for (size_t row = 0; row < 4; ++row) {
        float mean = 0.0F;
        for (size_t col = 0; col < 64; ++col) {
            mean += output.at(row, col);
        }
        mean /= 64.0F;

        float var = 0.0F;
        for (size_t col = 0; col < 64; ++col) {
            float diff = output.at(row, col) - mean;
            var += diff * diff;
        }
        var /= 64.0F;

        EXPECT_NEAR(mean, 0.0F, 1e-4) << "Row " << row << " mean not near 0";
        EXPECT_NEAR(var, 1.0F, 0.05F) << "Row " << row << " variance not near 1";
    }
}

// ===== Positional Encoding (RoPE) Tests =====

TEST(TransformerTest, RoPEApplication)
{
    // sequence of 4 tokens, d_model = 16, n_heads = 2 -> d_head = 8
    Tensor q({4, 16});
    Tensor k({4, 16});

    q.ones();
    k.ones();

    // apply_rope modifies in-place
    apply_rope(q, k, 8);

    // After RoPE, values should change and first position (pos=0) should just be rotation by 0
    // so pos=0 should remain 1.0
    for (size_t di = 0; di < 16; ++di) {
        EXPECT_FLOAT_EQ(q.at(0, di), 1.0F);
        EXPECT_FLOAT_EQ(k.at(0, di), 1.0F);
    }

    // RoPE is a per-head rotation: it must preserve the L2 norm of each
    // head's vector at every position. q is all ones, head_dim = 16/2 = 8,
    // so each head's squared norm must stay exactly 8.0.
    for (size_t pos = 1; pos < 4; ++pos) {
        for (size_t head = 0; head < 2; ++head) {
            float norm_sq = 0.0F;
            for (size_t d = 0; d < 8; ++d) {
                const float val = q.at(pos, head * 8 + d);
                norm_sq += val * val;
            }
            EXPECT_NEAR(norm_sq, 8.0F, 1e-4F)
                << "RoPE changed head norm at pos " << pos << " head " << head;
        }
    }

    // However, pos=1 should be different
    bool changed = false;
    for (size_t di = 0; di < 16; ++di) {
        if (std::abs(q.at(1, di) - 1.0F) > 1e-4F) {
            changed = true;
            break;
        }
    }
    EXPECT_TRUE(changed) << "RoPE did not modify position 1";
}

TEST(TransformerTest, RoPEContextScaling)
{
    Tensor q({2, 8});
    Tensor k({2, 8});
    q.ones();
    k.ones();

    const float scaled_base = compute_rope_base(DEFAULT_ROPE_BASE, 8, 16, 32);
    EXPECT_GT(scaled_base, DEFAULT_ROPE_BASE);

    Tensor q_scaled = q.copy();
    Tensor k_scaled = k.copy();
    apply_rope(q_scaled, k_scaled, 8, DEFAULT_ROPE_BASE, 0, 16, 32);

    EXPECT_FALSE(std::isnan(q_scaled.at(1, 0)));
    EXPECT_FALSE(std::isnan(k_scaled.at(1, 0)));
    EXPECT_NE(q_scaled.at(1, 0), q.at(1, 0));
    EXPECT_NE(k_scaled.at(1, 0), k.at(1, 0));
}

// ===== Attention Tests =====

TEST(TransformerTest, AttentionShape)
{
    MultiHeadAttention mha(64, 4);
    Tensor input({2, 8, 64});  // (batch, seq, d_model)
    input.rand();

    autograd::Node input_node(input, false);
    autograd::Node *output_node = mha.forward(&input_node);
    Tensor output = output_node->data;

    EXPECT_EQ(output.ndim(), 3U);
    EXPECT_EQ(output.shape()[0], 2U);
    EXPECT_EQ(output.shape()[1], 8U);
    EXPECT_EQ(output.shape()[2], 64U);
}

TEST(TransformerTest, CausalMask)
{
    // Use a small model to verify causal masking
    MultiHeadAttention mha(16, 2);
    Tensor input({1, 4, 16});  // (batch, seq, d_model)

    // Set initial values
    input.fill(1.0F);

    autograd::Node input_node(input, false);
    autograd::Node *out_full_node = mha.forward(&input_node);
    Tensor out_full = out_full_node->data;

    // With causal mask, changing token 3 should NOT change outputs for
    // tokens 0-2 (none of them can attend to position 3).
    Tensor input_modified({1, 4, 16});
    input_modified.fill(1.0F);
    for (size_t di = 0; di < 16; ++di) {
        input_modified.at(0, 3, di) = 99.0F;
    }

    autograd::Node input_modified_node(input_modified, false);
    autograd::Node *out_modified_node = mha.forward(&input_modified_node);
    Tensor out_modified = out_modified_node->data;

    // Outputs for tokens 0,1,2 should be practically identical
    for (size_t pos = 0; pos < 3; ++pos) {
        for (size_t di = 0; di < 16; ++di) {
            EXPECT_NEAR(out_full.at(0, pos, di), out_modified.at(0, pos, di), 1e-4F)
                << "Causal mask violated at pos " << pos << " dim " << di;
        }
    }
    // Token 3's own output SHOULD change (it attends to itself)
    bool token3_changed = false;
    for (size_t di = 0; di < 16; ++di) {
        if (std::abs(out_full.at(0, 3, di) - out_modified.at(0, 3, di)) > 1e-3F) {
            token3_changed = true;
            break;
        }
    }
    EXPECT_TRUE(token3_changed) << "Modifying token 3 did not change its own output";
}

// ===== FFN Tests =====

TEST(TransformerTest, FFNShape)
{
    FFN ffn(64, 256);
    Tensor input({2, 8, 64});
    input.rand();

    autograd::Node input_node(input, false);
    autograd::Node *output_node = ffn.forward(&input_node);
    Tensor output = output_node->data;

    EXPECT_EQ(output.ndim(), 3U);
    EXPECT_EQ(output.shape()[0], 2U);
    EXPECT_EQ(output.shape()[1], 8U);
    EXPECT_EQ(output.shape()[2], 64U);
}

// ===== Block Tests =====

TEST(TransformerTest, BlockForward)
{
    TransformerBlock block(64, 4, 256);
    Tensor input({2, 8, 64});  // Batched input
    input.rand();

    autograd::Node input_node(input, false);
    autograd::Node *output_node = block.forward(&input_node);
    Tensor output = output_node->data;

    EXPECT_EQ(output.ndim(), 3U);
    EXPECT_EQ(output.shape()[0], 2U);
    EXPECT_EQ(output.shape()[1], 8U);
    EXPECT_EQ(output.shape()[2], 64U);

    // Verify no NaN
    for (size_t idx = 0; idx < output.size(); ++idx) {
        EXPECT_FALSE(std::isnan(output[idx])) << "NaN at index " << idx;
        EXPECT_FALSE(std::isinf(output[idx])) << "Inf at index " << idx;
    }
}

TEST(TransformerTest, BlockBackward)
{
    TransformerBlock block(64, 4, 256);
    Tensor input({2, 4, 64});
    input.rand();

    // Analytic gradient of sum(output) w.r.t. the input, via autograd.
    // autograd::backward() requires a scalar loss node, so wrap the block
    // output the same way the other tests in this suite do.
    autograd::Node input_node(input, true);
    autograd::Node *out_node = block.forward(&input_node);
    Tensor out_data = out_node->data;

    Tensor loss_data({1});
    float loss_val = 0.0F;
    for (size_t i = 0; i < out_data.size(); ++i) loss_val += out_data[i];
    loss_data[0] = loss_val;
    autograd::Node loss(std::move(loss_data));
    loss.children = {out_node};
    loss.backward_fn = [out_node, &loss]() {
        for (size_t i = 0; i < out_node->data.size(); ++i) {
            out_node->grad[i] += loss.grad[0];
        }
    };
    autograd::backward(&loss);
    ASSERT_EQ(input_node.grad.size(), input.size());
    input_node.grad.syncToHost();

    // Numeric gradient via central differences on the same scalar loss.
    // Accumulate in double: the fp32 forward noise would otherwise dominate
    // the divided difference.
    auto loss_of = [&](const Tensor &x) {
        autograd::Node x_node(x, false);
        autograd::Node *o = block.forward(&x_node);
        Tensor d = o->data;
        d.syncToHost();
        double s = 0.0;
        for (size_t i = 0; i < d.size(); ++i) s += static_cast<double>(d[i]);
        delete o;
        return static_cast<float>(s);
    };

    // eps=1e-2: with eps=1e-3 the fp32 rounding noise of the ~500-element
    // loss sum (~1e-4 absolute) divided by 2*eps produced ~0.1 gradient
    // noise — larger than any real discrepancy. Central-difference
    // truncation stays O(eps^2) and is still negligible here.
    const float eps = 1e-2F;
    size_t checked = 0;
    float max_abs_err = 0.0F;
    // Check every 16th element (deterministic coverage of all positions)
    for (size_t idx = 0; idx < input.size(); idx += 16) {
        Tensor xp = input.copy();
        Tensor xm = input.copy();
        xp[idx] += eps;
        xm[idx] -= eps;
        float num_grad = (loss_of(xp) - loss_of(xm)) / (2.0F * eps);
        float analytic = input_node.grad[idx];
        EXPECT_FALSE(std::isnan(analytic)) << "NaN grad at " << idx;
        EXPECT_FALSE(std::isinf(analytic)) << "Inf grad at " << idx;
        const float err = std::abs(analytic - num_grad);
        max_abs_err = std::max(max_abs_err, err);
        // Central-diff on a deep block: allow fp noise, not sloppiness
        EXPECT_LT(err, 5e-2F) << "grad mismatch at flat index " << idx
                              << ": analytic=" << analytic << " numeric=" << num_grad;
        ++checked;
    }
    EXPECT_GT(checked, 0u);
    EXPECT_LT(max_abs_err, 5e-2F);
}

// ===== Model Tests =====

TEST(TransformerTest, ModelForward)
{
    ModelConfig config;
    config.vocab_size = 100;
    config.d_model = 32;
    config.n_heads = 4;
    config.n_layers = 2;
    config.d_ff = 128;
    config.max_seq_len = 16;

    TransformerModel model(config);

    // Simulate 2 batches, 4 tokens each
    Tensor tokens({2, 4});
    tokens.set_item(0, 0, 1.0F);
    tokens.set_item(0, 1, 5.0F);
    tokens.set_item(0, 2, 10.0F);
    tokens.set_item(0, 3, 50.0F);

    tokens.set_item(1, 0, 2.0F);
    tokens.set_item(1, 1, 6.0F);
    tokens.set_item(1, 2, 11.0F);
    tokens.set_item(1, 3, 51.0F);

    autograd::Node input_node(tokens, false);
    autograd::Node *logits_node = model.forward(&input_node);
    Tensor logits = logits_node->data;

    // Output should be (batch_size=2, seq_len=4, vocab_size=100)
    EXPECT_EQ(logits.ndim(), 3U);
    EXPECT_EQ(logits.shape()[0], 2U);
    EXPECT_EQ(logits.shape()[1], 4U);
    EXPECT_EQ(logits.shape()[2], 100U);

    // Verify no NaN/Inf in logits
    for (size_t idx = 0; idx < logits.size(); ++idx) {
        EXPECT_FALSE(std::isnan(logits[idx])) << "NaN in logits at index " << idx;
        EXPECT_FALSE(std::isinf(logits[idx])) << "Inf in logits at index " << idx;
    }
}
}  // namespace test
}  // namespace serius
