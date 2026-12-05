#include <gtest/gtest.h>

#include "infer/sampler.h"
#include "tensor/tensor.h"


TEST(Sampler, Greedy)
{
    serius::infer::Sampler sampler(1.0f, 0, 1.0f, 42u);
    std::vector<size_t> shape = {10};
    serius::core::Tensor logits(shape);
    logits.fill(0.f);
    logits[3] = 1.f;
    int tok = sampler.sample_greedy(logits);
    EXPECT_EQ(tok, 3);
}

TEST(Sampler, SampleFromLogits)
{
    serius::infer::Sampler sampler(0.5f, 5, 0.9f, 123u);
    std::vector<size_t> shape = {1, 4};
    serius::core::Tensor logits(shape);
    logits.at(0, 0) = 0.1f;
    logits.at(0, 1) = 0.2f;
    logits.at(0, 2) = 10.f;
    logits.at(0, 3) = 0.1f;
    int tok = sampler.sample(logits);
    // Logit 10.0 at index 2 dominates after temperature/top-p filtering,
    // so sampling must essentially always return token 2.
    EXPECT_EQ(tok, 2);
}

TEST(Sampler, TopKOneIsDeterministicArgmax)
{
    // top_k=1 must reduce sampling to pure argmax, every single time.
    serius::infer::Sampler sampler(1.0f, 1, 1.0f, 7u);
    std::vector<size_t> shape = {8};
    serius::core::Tensor logits(shape);
    logits.fill(-5.0f);
    logits[3] = 2.0f;
    logits[6] = 4.0f;  // argmax

    for (int i = 0; i < 50; ++i) {
        EXPECT_EQ(sampler.sample(logits), 6) << "iteration " << i;
    }
}

TEST(Sampler, TopKRestrictsCandidateSet)
{
    // With top_k=2 only the two highest logits may ever be sampled, and the
    // top-1 token must dominate given a large logit gap.
    serius::infer::Sampler sampler(1.0f, 2, 1.0f, 99u);
    std::vector<size_t> shape = {8};
    serius::core::Tensor logits(shape);
    logits.fill(-20.0f);
    logits[5] = 8.0f;  // top-1
    logits[2] = 4.0f;  // top-2

    int count_top1 = 0;
    int count_top2 = 0;
    for (int i = 0; i < 300; ++i) {
        int tok = sampler.sample(logits);
        ASSERT_TRUE(tok == 5 || tok == 2) << "token " << tok << " outside top-2";
        if (tok == 5) ++count_top1;
        if (tok == 2) ++count_top2;
    }
    EXPECT_GT(count_top1, count_top2);
    EXPECT_GT(count_top1, 250);  // p(top1) ~= 1 after softmax over {8,4}
}
