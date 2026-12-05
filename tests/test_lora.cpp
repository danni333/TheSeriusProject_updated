#include <gtest/gtest.h>

#include <cmath>
#include <filesystem>
#include <numeric>

#include "autograd/node.h"
#include "blas/blas.h"
#include "lora/lora_adapter.h"
#include "lora/lora_linear.h"
#include "tensor/tensor.h"

using namespace serius;
using namespace serius::core;
using namespace serius::lora;

namespace {
const std::string TEST_LORA_FILE = "test_lora.bin";

void cleanup()
{
    std::filesystem::remove(TEST_LORA_FILE);
}
}  // namespace

class LoRATest : public ::testing::Test
{
   protected:
    void TearDown() override { cleanup(); }
};

TEST_F(LoRATest, InitBZeroMeansNoChange)
{
    // B is initialized to zero, so initially LoRA delta = 0
    // Output should equal base W*x
    autograd::Node W(Tensor({4, 3}));  // d_out=4, d_in=3
    // Non-uniform weights: a bug that reads the transpose view at wrong
    // offsets must change the result (uniform data would mask it).
    for (size_t i = 0; i < W.data.size(); ++i) W.data.data()[i] = 0.25f * static_cast<float>(i + 1);

    LoRALinear lora(W, 2);  // rank=2

    // B should be zero
    for (size_t i = 0; i < lora.B().data.size(); i++) {
        EXPECT_FLOAT_EQ(lora.B().data.data()[i], 0.0f);
    }

    // Forward should match base
    Tensor x({1, 3});
    x.fill(1.0f);

    Tensor base_out = blas::matmul(x, W.data.transpose());
    Tensor lora_out = lora.forward(x);

    // Hand-computed: x = [1,1,1] -> base(0,i) = sum_j W(i,j), W row-major (4,3)
    for (size_t i = 0; i < 4; ++i) {
        float expected = W.data.data()[i * 3] + W.data.data()[i * 3 + 1] + W.data.data()[i * 3 + 2];
        EXPECT_FLOAT_EQ(base_out.data()[i], expected) << "base matmul wrong at " << i;
    }

    ASSERT_EQ(base_out.shape(), lora_out.shape());
    for (size_t i = 0; i < base_out.size(); i++) {
        EXPECT_NEAR(base_out.data()[i], lora_out.data()[i], 1e-5f);
    }
}

TEST_F(LoRATest, LoRAChangesOutput)
{
    autograd::Node W(Tensor({4, 3}));
    W.data.fill(1.0f);

    LoRALinear lora(W, 2);

    // Set B to non-zero so LoRA actually changes output
    lora.B().data.fill(0.5f);

    Tensor x({1, 3});
    x.fill(1.0f);

    Tensor base_out = blas::matmul(x, W.data.transpose());
    Tensor lora_out = lora.forward(x);

    // Hand-computed expected value:
    //   base = x·W^T = 3.0 everywhere (x=ones(3), W=ones(4,3))
    //   xa[r] = sum_j A[r][j]  (x=ones)
    //   delta = scaling * (xa·B^T) = 1.0 * 0.5 * (xa[0]+xa[1])  (B=0.5, alpha=rank=2)
    float xa0 = 0.0f, xa1 = 0.0f;
    for (size_t j = 0; j < 3; ++j) {
        xa0 += lora.A().data.data()[j];        // A is (rank=2, d_in=3), row-major
        xa1 += lora.A().data.data()[3 + j];
    }
    const float expected = 3.0f + lora.scaling() * 0.5f * (xa0 + xa1);

    for (size_t i = 0; i < lora_out.size(); i++) {
        EXPECT_NEAR(lora_out.data()[i], expected, 1e-4f)
            << "LoRA output wrong at " << i << ": got " << lora_out.data()[i]
            << " expected " << expected;
    }
}

TEST_F(LoRATest, MergeAndUnmerge)
{
    autograd::Node W(Tensor({4, 3}));
    W.data.fill(1.0f);

    LoRALinear lora(W, 2, 2.0f);

    // Set A and B to known values
    lora.A().data.fill(0.1f);
    lora.B().data.fill(0.5f);

    // Get output before merge
    Tensor x({1, 3});
    x.fill(1.0f);
    Tensor before_merge = lora.forward(x);

    // Save original W
    Tensor W_original = W.data.copy();

    // Merge
    lora.merge();
    EXPECT_TRUE(lora.is_merged());

    // After merge, forward should give same result (but through W directly)
    Tensor after_merge = lora.forward(x);
    for (size_t i = 0; i < before_merge.size(); i++) {
        EXPECT_NEAR(before_merge.data()[i], after_merge.data()[i], 1e-4f);
    }

    // W should have changed
    bool w_changed = false;
    for (size_t i = 0; i < W.data.size(); i++) {
        if (std::abs(W.data.data()[i] - W_original.data()[i]) > 1e-6f) {
            w_changed = true;
            break;
        }
    }
    EXPECT_TRUE(w_changed);

    // Exact merged weights: W(i,j) = 1 + scaling * sum_r B(i,r)*A(r,j)
    // B = 0.5 everywhere, scaling = 1 -> W(i,j) = 1 + 0.5*(A[0][j]+A[1][j])
    for (size_t i = 0; i < 4; ++i) {
        for (size_t j = 0; j < 3; ++j) {
            const float expected_w =
                1.0f + lora.scaling() * 0.5f * (lora.A().data.data()[j] + lora.A().data.data()[3 + j]);
            EXPECT_NEAR(W.data.data()[i * 3 + j], expected_w, 1e-5f)
                << "merged W wrong at (" << i << "," << j << ")";
        }
    }

    // Unmerge
    lora.unmerge();
    EXPECT_FALSE(lora.is_merged());

    // W should be back to original
    for (size_t i = 0; i < W.data.size(); i++) {
        EXPECT_NEAR(W.data.data()[i], W_original.data()[i], 1e-5f);
    }
}

TEST_F(LoRATest, Parameters)
{
    autograd::Node W(Tensor({8, 4}));
    LoRALinear lora(W, 2);

    auto params = lora.parameters();
    EXPECT_EQ(params.size(), 2u);  // A and B

    // A: (rank=2, d_in=4) = 8 params
    // B: (d_out=8, rank=2) = 16 params
    size_t total = 0;
    for (auto *p : params) total += p->data.size();
    EXPECT_EQ(total, 8u + 16u);
}

TEST_F(LoRATest, RankConstraint)
{
    autograd::Node W(Tensor({16, 8}));
    LoRALinear lora(W, 4);

    EXPECT_EQ(lora.rank(), 4);
    EXPECT_EQ(lora.A().data.shape()[0], 4u);   // rank
    EXPECT_EQ(lora.A().data.shape()[1], 8u);   // d_in
    EXPECT_EQ(lora.B().data.shape()[0], 16u);  // d_out
    EXPECT_EQ(lora.B().data.shape()[1], 4u);   // rank
}

// ============================================================
// LoRA Adapter Tests
// ============================================================

TEST_F(LoRATest, AdapterAddLayer)
{
    LoRAConfig config;
    config.rank = 4;
    config.target_modules = {"q_proj", "v_proj"};

    LoRAAdapter adapter(config);

    autograd::Node W1(Tensor({8, 4}));
    autograd::Node W2(Tensor({8, 4}));

    adapter.add_layer("layer0.q_proj", W1);
    adapter.add_layer("layer0.v_proj", W2);

    EXPECT_EQ(adapter.num_layers(), 2u);
    EXPECT_NE(adapter.get_layer("layer0.q_proj"), nullptr);
    EXPECT_NE(adapter.get_layer("layer0.v_proj"), nullptr);
    EXPECT_EQ(adapter.get_layer("nonexistent"), nullptr);
}

TEST_F(LoRATest, AdapterShouldAdapt)
{
    LoRAConfig config;
    config.target_modules = {"q_proj", "v_proj"};
    LoRAAdapter adapter(config);

    EXPECT_TRUE(adapter.should_adapt("layer0.q_proj.weight"));
    EXPECT_TRUE(adapter.should_adapt("layer5.v_proj"));
    EXPECT_FALSE(adapter.should_adapt("layer0.k_proj"));
    EXPECT_FALSE(adapter.should_adapt("embedding"));
}

TEST_F(LoRATest, AdapterTrainableParams)
{
    LoRAConfig config;
    config.rank = 2;
    LoRAAdapter adapter(config);

    autograd::Node W(Tensor({8, 4}));
    adapter.add_layer("test", W);

    // A: 2*4=8, B: 8*2=16, total = 24
    EXPECT_EQ(adapter.num_trainable_params(), 24u);
    EXPECT_EQ(adapter.trainable_bytes(), 24u * sizeof(float));
}

TEST_F(LoRATest, AdapterSaveLoad)
{
    LoRAConfig config;
    config.rank = 2;
    LoRAAdapter adapter(config);

    autograd::Node W(Tensor({4, 3}));
    W.data.fill(1.0f);
    auto &layer = adapter.add_layer("proj", W);

    // Set specific values
    layer.A().data.fill(0.3f);
    layer.B().data.fill(0.7f);

    // Save
    adapter.save(TEST_LORA_FILE);

    // Create new adapter with same structure
    LoRAConfig config2;
    config2.rank = 2;
    LoRAAdapter adapter2(config2);

    autograd::Node W2(Tensor({4, 3}));
    W2.data.fill(1.0f);
    adapter2.add_layer("proj", W2);

    // Load
    adapter2.load(TEST_LORA_FILE);

    // Verify values match
    auto *loaded = adapter2.get_layer("proj");
    ASSERT_NE(loaded, nullptr);

    for (size_t i = 0; i < loaded->A().data.size(); i++) {
        EXPECT_NEAR(loaded->A().data.data()[i], 0.3f, 1e-5f);
    }
    for (size_t i = 0; i < loaded->B().data.size(); i++) {
        EXPECT_NEAR(loaded->B().data.data()[i], 0.7f, 1e-5f);
    }
}

TEST_F(LoRATest, AdapterMergeAll)
{
    LoRAConfig config;
    config.rank = 2;
    LoRAAdapter adapter(config);

    autograd::Node W1(Tensor({4, 3}));
    autograd::Node W2(Tensor({4, 3}));
    W1.data.fill(1.0f);
    W2.data.fill(2.0f);

    adapter.add_layer("layer1", W1);
    adapter.add_layer("layer2", W2);

    adapter.merge_all();

    EXPECT_TRUE(adapter.get_layer("layer1")->is_merged());
    EXPECT_TRUE(adapter.get_layer("layer2")->is_merged());

    adapter.unmerge_all();

    EXPECT_FALSE(adapter.get_layer("layer1")->is_merged());
    EXPECT_FALSE(adapter.get_layer("layer2")->is_merged());
}
