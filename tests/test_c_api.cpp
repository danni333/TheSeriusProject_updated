#include <gtest/gtest.h>

#include <chrono>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <nlohmann/json.hpp>
#include <string>
#include <vector>

#include "serius/serius.h"
#include "tokenizer/bpe.h"

namespace {

struct TempModelDir
{
    std::filesystem::path dir;

    TempModelDir()
    {
        const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
        dir = std::filesystem::temp_directory_path() / ("serius_c_api_test_" + std::to_string(stamp));
        std::filesystem::create_directories(dir);

        serius::BPETokenizer tok;
        tok.save((dir / "tokenizer.json").string());

        nlohmann::json cfg = {
            {"vocab_size", tok.vocab_size()},
            {"hidden_size", 64},
            {"num_hidden_layers", 1},
            {"num_attention_heads", 4},
            {"num_key_value_heads", 4},
            {"intermediate_size", 128},
            {"max_position_embeddings", 64},
        };
        std::ofstream ofs(dir / "config.json");
        ofs << cfg.dump(2);
    }

    ~TempModelDir()
    {
        std::error_code ec;
        std::filesystem::remove_all(dir, ec);
    }
};

struct StreamCapture
{
    std::string combined;
    int calls = 0;
};

int on_token_capture(const char *piece, void *user_data)
{
    auto *cap = static_cast<StreamCapture *>(user_data);
    if (piece != nullptr) {
        cap->combined += piece;
    }
    ++cap->calls;
    return 0;
}

}  // namespace

TEST(CApiTest, VersionAndErrorOnMissingModel)
{
    ASSERT_NE(serius_version(), nullptr);
    EXPECT_NE(std::strlen(serius_version()), 0u);

    serius_model_params mp = serius_model_params_default();
    mp.gpu_mode = SERIUS_GPU_CPU;
    serius_model_t *bad = serius_model_load("nonexistent_serius_model_path_12345.gguf", &mp);
    EXPECT_EQ(bad, nullptr);
    ASSERT_NE(serius_last_error(), nullptr);
    EXPECT_NE(std::strlen(serius_last_error()), 0u);
}

TEST(CApiTest, ModelContextTokenizeEmbedGenerateAndChat)
{
    TempModelDir tmp;
    serius_model_params mp = serius_model_params_default();
    mp.gpu_mode = SERIUS_GPU_CPU;

    serius_model_t *model = serius_model_load(tmp.dir.string().c_str(), &mp);
    ASSERT_NE(model, nullptr) << serius_last_error();

    EXPECT_GE(serius_model_vocab_size(model), 260);
    EXPECT_EQ(serius_model_context_length(model), 64u);
    EXPECT_EQ(serius_model_hidden_size(model), 64u);

    // Tokenize / detokenize round-trip.
    const int32_t needed = serius_tokenize(model, "hello", 0, nullptr, 0);
    ASSERT_GT(needed, 0);
    std::vector<int32_t> tokens(static_cast<size_t>(needed));
    EXPECT_EQ(serius_tokenize(model, "hello", 0, tokens.data(), needed), needed);

    char detok[128] = {};
    const int32_t detok_len = serius_detokenize(model, tokens.data(), needed, detok, sizeof(detok));
    ASSERT_GT(detok_len, 0);
    EXPECT_STREQ(detok, "hello");

    // Embeddings.
    const int32_t dim = serius_embed(model, "hello", nullptr, 0);
    ASSERT_EQ(dim, 64);
    std::vector<float> vec(static_cast<size_t>(dim), 0.0f);
    EXPECT_EQ(serius_embed(model, "hello", vec.data(), dim), dim);

    // Context generation + streaming callback.
    serius_context_t *ctx = serius_context_create(model);
    ASSERT_NE(ctx, nullptr) << serius_last_error();

    serius_generate_params gp = serius_generate_params_default();
    gp.max_tokens = 4;
    gp.temperature = 0.0f;
    gp.seed = 7;

    StreamCapture cap;
    char *gen = serius_generate_alloc(ctx, "hi", &gp, on_token_capture, &cap);
    ASSERT_NE(gen, nullptr) << serius_last_error();
    serius_free_string(gen);

    // Multi-turn chat reusing context KV cache, then reset.
    char *chat1 = serius_chat_alloc(ctx, "[{\"role\":\"user\",\"content\":\"hi\"}]", &gp, nullptr, nullptr);
    ASSERT_NE(chat1, nullptr) << serius_last_error();
    serius_free_string(chat1);

    char buf[256] = {};
    const int32_t chat2_len =
        serius_chat(ctx, "[{\"role\":\"user\",\"content\":\"hi\"},{\"role\":\"user\",\"content\":\"again\"}]", &gp,
                    buf, sizeof(buf), nullptr, nullptr);
    EXPECT_GE(chat2_len, 0);

    serius_context_reset(ctx);
    serius_context_free(ctx);
    serius_model_free(model);
}
