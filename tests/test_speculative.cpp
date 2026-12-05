#include <gtest/gtest.h>

#include <vector>

#include "infer/speculative.h"
#include "tensor/tensor.h"

namespace {

serius::core::Tensor make_logits(std::size_t vocab_size, int chosen_token)
{
    serius::core::Tensor logits({vocab_size});
    logits.fill(0.0f);
    logits[static_cast<size_t>(chosen_token)] = 12.0f;
    return logits;
}

}  // namespace

TEST(SpeculativeDecoder, GeneratesAdditionalTokens)
{
    auto draft = [](const std::vector<int> &sequence) {
        static_cast<void>(sequence);
        return make_logits(16, 7);
    };

    auto target = [](const std::vector<int> &sequence) {
        static_cast<void>(sequence);
        return make_logits(16, 7);
    };

    serius::infer::SpeculativeDecoder decoder(draft, target, serius::infer::Sampler(1.0f, 0, 1.0f, 123u), 2, 2, 123u);

    std::vector<int> prompt = {1, 2};
    auto result = decoder.generate(prompt, 4);

    // generate() loops while sequence.size() < prompt + max_tokens, but each
    // iteration may append up to gamma draft tokens + 1 bonus token, so the
    // result can overshoot max_tokens by at most gamma (=2 here).
    EXPECT_GE(result.size(), prompt.size() + 4);
    EXPECT_LE(result.size(), prompt.size() + 4 + 2);
    EXPECT_GT(decoder.metrics().draft_steps, 0u);
    // Draft and target produce identical peaked distributions, so
    // accept_prob == min(1, p/p) == 1 for every drafted token: nothing may
    // ever be rejected and the acceptance rate must be exactly 1.
    EXPECT_EQ(decoder.metrics().rejected_tokens, 0u);
    EXPECT_EQ(decoder.metrics().accepted_tokens, decoder.metrics().drafted_tokens);
    EXPECT_FLOAT_EQ(decoder.metrics().acceptance_rate, 1.0f);
}

TEST(SpeculativeDecoder, AcceptsWhenDraftAndTargetMatch)
{
    auto model = [](const std::vector<int> &sequence) {
        static_cast<void>(sequence);
        return make_logits(16, 9);
    };

    serius::infer::SpeculativeDecoder decoder(model, model, serius::infer::Sampler(1.0f, 0, 1.0f, 42u), 4, 2, 42u);

    std::vector<int> prompt = {1};
    auto result = decoder.generate(prompt, 3);

    EXPECT_GT(result.size(), prompt.size());
    EXPECT_GT(decoder.metrics().accepted_tokens, 0u);
}

TEST(SpeculativeDecoder, ContinuesAfterRejection)
{
    // Draft proposes token 7, target strongly prefers token 9 — every draft
    // is rejected. Generation must still reach max_tokens (previously it
    // stopped after the first rejection).
    auto draft = [](const std::vector<int> &) { return make_logits(16, 7); };
    auto target = [](const std::vector<int> &) { return make_logits(16, 9); };

    serius::infer::SpeculativeDecoder decoder(draft, target, serius::infer::Sampler(1.0f, 0, 1.0f, 7u), 3, 2, 7u);

    std::vector<int> prompt = {1};
    auto result = decoder.generate(prompt, 6);

    EXPECT_EQ(result.size(), prompt.size() + 6);
    EXPECT_GT(decoder.metrics().rejected_tokens, 0u);
    EXPECT_LE(decoder.metrics().acceptance_rate, 1.0f);
}
