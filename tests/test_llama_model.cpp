#include <gtest/gtest.h>

#include <cmath>
#include <cstdio>
#include <fstream>
#include <vector>

#include "autograd/node.h"
#include "infer/llama_inference.h"
#include "io/hf_llama_loader.h"
#include "transformer/llama_model.h"

namespace {

using serius::model::LLamaConfig;
using serius::model::LLaMAModel;

LLamaConfig tiny_llama_config()
{
    LLamaConfig c;
    c.vocab_size = 256;
    c.hidden_size = 64;
    c.num_attention_heads = 4;
    c.num_key_value_heads = 4;
    c.num_hidden_layers = 2;
    c.intermediate_size = 128;
    c.max_position_embeddings = 128;
    c.rms_norm_eps = 1e-5f;
    c.rope_theta = 10000.0f;
    return c;
}

void fill_node(serius::core::autograd::Node *node, float scale, bool ones = false)
{
    if (node == nullptr) {
        return;
    }
    for (size_t i = 0; i < node->data.size(); ++i) {
        node->data[i] = ones ? 1.0f : scale * std::sin(static_cast<float>(i + 1) * 0.37f);
    }
}

void fill_tiny_model(LLaMAModel &model)
{
    fill_node(model.embed_tokens(), 0.5f);
    fill_node(model.norm_weight(), 1.0f, true);
    fill_node(model.lm_head(), 0.5f);
    for (const auto &block_ptr : model.layers()) {
        auto &block = *block_ptr;
        fill_node(block.input_layernorm_weight.get(), 1.0f, true);
        fill_node(block.q_proj.get(), 0.1f);
        fill_node(block.k_proj.get(), 0.1f);
        fill_node(block.v_proj.get(), 0.1f);
        fill_node(block.o_proj.get(), 0.1f);
        fill_node(block.post_attention_layernorm_weight.get(), 1.0f, true);
        fill_node(block.gate_proj.get(), 0.1f);
        fill_node(block.up_proj.get(), 0.1f);
        fill_node(block.down_proj.get(), 0.1f);
    }
}

}  // namespace

TEST(LLaMAModel, ForwardShape)
{
    LLamaConfig config = tiny_llama_config();
    LLaMAModel model(config);
    const size_t seq_len = 4;
    serius::core::Tensor ids_tensor({seq_len});
    ids_tensor[0] = 1.0f;
    ids_tensor[1] = 2.0f;
    ids_tensor[2] = 3.0f;
    ids_tensor[3] = 4.0f;
    serius::core::autograd::Node input_node(std::move(ids_tensor), false);

    serius::core::autograd::Node *logits = model.forward(&input_node);
    ASSERT_NE(logits, nullptr);
    ASSERT_EQ(logits->data.shape().size(), 2u);
    EXPECT_EQ(logits->data.shape()[0], seq_len);
    EXPECT_EQ(logits->data.shape()[1], config.vocab_size);

    logits->data.syncToHost();
    for (size_t i = 0; i < logits->data.size(); ++i) {
        EXPECT_TRUE(std::isfinite(logits->data[i])) << "non-finite logit at " << i;
    }

    // Determinism: identical input must give bitwise-identical logits.
    serius::core::Tensor ids2({seq_len});
    ids2[0] = 1.0f; ids2[1] = 2.0f; ids2[2] = 3.0f; ids2[3] = 4.0f;
    serius::core::autograd::Node input2(std::move(ids2), false);
    serius::core::autograd::Node *logits2 = model.forward(&input2);
    logits2->data.syncToHost();
    ASSERT_EQ(logits->data.size(), logits2->data.size());
    for (size_t i = 0; i < logits->data.size(); ++i) {
        EXPECT_FLOAT_EQ(logits->data[i], logits2->data[i]) << "nondeterministic logit at " << i;
    }
}

TEST(LLaMAModel, Gemma2CpuInferenceUsesExplicitHeadAndRotaryDimensions)
{
    LLamaConfig config = tiny_llama_config();
    config.architecture = serius::model::ModelArchitecture::kGemma2;
    config.head_dim = 20;
    config.rotary_dimension_count = 16;
    config.partial_rotary = true;
    config.norm_weight_offset = 1.0F;
    config.embedding_scale = std::sqrt(static_cast<float>(config.hidden_size));
    config.attention_softcap = 50.0F;
    config.logit_softcap = 30.0F;
    config.sliding_window_size = 2;
    LLaMAModel model(config);
    fill_tiny_model(model);
    for (const auto &block_ptr : model.layers()) {
        fill_node(block_ptr->pre_feedforward_layernorm_weight.get(), 1.0f, true);
        fill_node(block_ptr->post_feedforward_layernorm_weight.get(), 1.0f, true);
    }

    serius::core::Tensor ids({3});
    ids[0] = 1.0f;
    ids[1] = 2.0f;
    ids[2] = 3.0f;
    serius::infer::KVCache cache;
    const serius::core::Tensor logits = serius::infer::llama_forward_inference_last(model, ids, &cache);

    ASSERT_EQ(logits.shape(), (std::vector<size_t>{1, config.vocab_size}));
    ASSERT_EQ(cache.layers.size(), config.num_hidden_layers);
    for (size_t i = 0; i < logits.size(); ++i) {
        EXPECT_TRUE(std::isfinite(logits[i])) << "non-finite logit at " << i;
    }
}

TEST(LLaMAModel, LoadConfigFromString)
{
    std::string json = R"({
        "vocab_size": 32000,
        "hidden_size": 2048,
        "num_attention_heads": 32,
        "num_key_value_heads": 4,
        "num_hidden_layers": 22,
        "intermediate_size": 5632,
        "max_position_embeddings": 2048,
        "rms_norm_eps": 1e-5
    })";
    std::string path = "test_llama_config.json";
    std::ofstream f(path);
    ASSERT_TRUE(f);
    f << json;
    f.close();
    serius::model::LLamaConfig c = serius::io::load_llama_config(path);
    EXPECT_EQ(c.vocab_size, 32000u);
    EXPECT_EQ(c.hidden_size, 2048u);
    EXPECT_EQ(c.num_key_value_heads, 4u);
    std::remove(path.c_str());
}

TEST(LLaMAInference, SlidingWindowChangesCachedInferenceAndDecode)
{
    LLamaConfig full_config = tiny_llama_config();
    full_config.hidden_size = 8;
    full_config.num_attention_heads = 2;
    full_config.num_key_value_heads = 2;
    full_config.num_hidden_layers = 1;
    full_config.intermediate_size = 16;
    full_config.sliding_window_size = 0;

    LLamaConfig window_config = full_config;
    window_config.sliding_window_size = 2;
    LLaMAModel full_model(full_config);
    LLaMAModel window_model(window_config);
    fill_tiny_model(full_model);
    fill_tiny_model(window_model);

    serius::core::Tensor ids({5});
    for (size_t i = 0; i < ids.size(); ++i) {
        ids[i] = static_cast<float>(i + 1);
    }
    serius::infer::KVCache full_prefill_cache;
    serius::infer::KVCache window_prefill_cache;
    const serius::core::Tensor full_logits =
        serius::infer::llama_forward_inference(full_model, ids, &full_prefill_cache);
    const serius::core::Tensor window_logits =
        serius::infer::llama_forward_inference(window_model, ids, &window_prefill_cache);
    ASSERT_EQ(full_prefill_cache.layers.size(), 1u);
    ASSERT_EQ(window_prefill_cache.layers.size(), 1u);
    EXPECT_EQ(full_prefill_cache.layers[0].current_len, ids.size());
    EXPECT_EQ(window_prefill_cache.layers[0].current_len, ids.size());
    ASSERT_EQ(full_logits.shape().back(), full_config.vocab_size);
    ASSERT_EQ(window_logits.shape().back(), full_config.vocab_size);

    float max_window_diff = 0.0f;
    for (size_t i = 0; i < full_config.vocab_size; ++i) {
        const float diff = std::abs(full_logits[full_logits.size() - full_config.vocab_size + i] -
                                    window_logits[window_logits.size() - full_config.vocab_size + i]);
        if (diff > max_window_diff) {
            max_window_diff = diff;
        }
    }
    EXPECT_GT(max_window_diff, 1e-5f);

    serius::infer::KVCache full_decode_cache;
    serius::infer::KVCache window_decode_cache;
    serius::core::Tensor full_decode_logits;
    serius::core::Tensor window_decode_logits;
    for (size_t i = 0; i < ids.size(); ++i) {
        full_decode_logits =
            serius::infer::llama_forward_single_token(full_model, static_cast<int>(ids[i]), i, &full_decode_cache);
        window_decode_logits = serius::infer::llama_forward_single_token(
            window_model, static_cast<int>(ids[i]), i, &window_decode_cache);
    }
    ASSERT_EQ(full_decode_logits.size(), window_decode_logits.size());
    float max_decode_diff = 0.0f;
    for (size_t i = 0; i < full_decode_logits.size(); ++i) {
        const float diff = std::abs(full_decode_logits[i] - window_decode_logits[i]);
        if (diff > max_decode_diff) {
            max_decode_diff = diff;
        }
    }
    EXPECT_GT(max_decode_diff, 1e-5f);
}
