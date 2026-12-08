#include <gtest/gtest.h>

#include <cmath>
#include <cstring>
#include <deque>
#include <filesystem>
#include <fstream>
#include <random>
#include <string>
#include <vector>

#include "io/gguf_writer.h"
#include "io/gguf_loader.h"
#include "io/safetensors.h"
#include "io/hf_llama_loader.h"
#include "transformer/llama_model.h"

using namespace serius;
using core::Tensor;

namespace {

struct TinyCfg
{
    size_t vocab = 64;
    size_t hidden = 64;
    size_t heads = 4;
    size_t kv_heads = 2;
    size_t layers = 2;
    size_t inter = 128;
};

Tensor make_tensor(std::initializer_list<size_t> shape, std::mt19937 &rng, float scale = 0.1f)
{
    Tensor t(std::vector<size_t>(shape), hal::DType::Float32);
    std::uniform_real_distribution<float> dist(-scale, scale);
    for (size_t i = 0; i < t.size(); ++i) {
        t[{i}] = dist(rng);
    }
    return t;
}

/// Write a minimal HF model dir: config.json + model.safetensors (+ optional tokenizer.json).
// Cleanup that tolerates transient file locks (AV/OneDrive/indexer on
// Windows) — a locked leftover must not abort the whole test body.
void rm_rf(const std::filesystem::path &p)
{
    std::error_code ec;
    std::filesystem::remove_all(p, ec);
    ec.clear();
    std::filesystem::remove(p, ec);
}

void write_hf_dir(const std::filesystem::path &dir, const TinyCfg &c,
                  const std::string &model_type, bool with_tokenizer, std::mt19937 &rng)
{
    std::filesystem::create_directories(dir);

    {
        std::ofstream cfg(dir / "config.json");
        cfg << "{"
            << "\"model_type\":\"" << model_type << "\","
            << "\"architectures\":[\"" << (model_type == "qwen2" ? "Qwen2ForCausalLM" : "LlamaForCausalLM") << "\"],"
            << "\"vocab_size\":" << c.vocab << ","
            << "\"hidden_size\":" << c.hidden << ","
            << "\"num_attention_heads\":" << c.heads << ","
            << "\"num_key_value_heads\":" << c.kv_heads << ","
            << "\"num_hidden_layers\":" << c.layers << ","
            << "\"intermediate_size\":" << c.inter << ","
            << "\"max_position_embeddings\":512,"
            << "\"rms_norm_eps\":1e-5,"
            << "\"rope_theta\":10000.0"
            << (model_type == "mixtral"
                    ? ",\"num_local_experts\":8,\"num_experts_per_tok\":2"
                    : "")
            << "}\n";
    }

    const size_t kv_dim = c.kv_heads * (c.hidden / c.heads);
    // SafetensorsWriter keeps raw pointers — tensors must outlive save().
    std::deque<Tensor> keep;
    io::SafetensorsWriter w;
    auto add = [&](const std::string &name, std::initializer_list<size_t> shape) {
        keep.push_back(make_tensor(shape, rng));
        w.add_tensor(name, keep.back());
    };
    add("model.embed_tokens.weight", {c.vocab, c.hidden});
    add("model.norm.weight", {c.hidden});
    for (size_t l = 0; l < c.layers; ++l) {
        const std::string p = "model.layers." + std::to_string(l) + ".";
        add(p + "input_layernorm.weight", {c.hidden});
        add(p + "self_attn.q_proj.weight", {c.hidden, c.hidden});
        add(p + "self_attn.k_proj.weight", {kv_dim, c.hidden});
        add(p + "self_attn.v_proj.weight", {kv_dim, c.hidden});
        add(p + "self_attn.o_proj.weight", {c.hidden, c.hidden});
        add(p + "post_attention_layernorm.weight", {c.hidden});
        add(p + "mlp.gate_proj.weight", {c.inter, c.hidden});
        add(p + "mlp.up_proj.weight", {c.inter, c.hidden});
        add(p + "mlp.down_proj.weight", {c.hidden, c.inter});
    }
    w.save((dir / "model.safetensors").string());

    if (with_tokenizer) {
        // tiny HF tokenizer.json: vocab + one merge + added special token
        std::ofstream tj(dir / "tokenizer.json");
        tj << "{\"model\":{\"vocab\":{\"<s>\":0,\"a\":1,\"b\":2,\"ab\":3,\"</s>\":4},"
           << "\"merges\":[\"a b\"]},"
           << "\"added_tokens\":[{\"id\":4,\"content\":\"</s>\",\"special\":true}]}\n";
        std::ofstream tc(dir / "tokenizer_config.json");
        tc << "{\"bos_token\":\"<s>\",\"eos_token\":\"</s>\"}\n";
    }
}

}  // namespace

TEST(GGUFWritTest, WritesValidGgufReadableByLoader)
{
    std::mt19937 rng(42);
    const auto dir = std::filesystem::temp_directory_path() / "serius_ggufw_test1";
    const auto out = dir.parent_path() / "serius_ggufw_test1.gguf";
    rm_rf(dir);
    rm_rf(out);

    TinyCfg c;
    write_hf_dir(dir, c, "qwen2", false, rng);

    ASSERT_TRUE(io::write_hf_dir_to_gguf(dir.string(), out.string()));
    ASSERT_TRUE(std::filesystem::exists(out));

    auto meta = io::load_gguf_metadata(out.string());
    ASSERT_TRUE(meta.valid);
    EXPECT_EQ(meta.n_tensors, 2 + c.layers * 9);  // embd + norm + 9/layer (no lm_head)

    EXPECT_EQ(io::gguf_architecture(out.string()), "qwen2");

    auto cfg = io::gguf_to_model_config(out.string());
    EXPECT_EQ(cfg.d_model, c.hidden);
    EXPECT_EQ(cfg.n_layers, c.layers);
    EXPECT_EQ(cfg.n_heads, c.heads);
    EXPECT_EQ(cfg.n_kv_heads, c.kv_heads);
    EXPECT_EQ(cfg.d_ff, c.inter);

    auto tensors = io::load_all_tensors(out.string(), nullptr);
    ASSERT_FALSE(tensors.empty());

    // spot-check shapes (GGUF dims are reversed vs HF)
    auto it = tensors.find("blk.0.attn_k.weight");
    ASSERT_NE(it, tensors.end());
    EXPECT_EQ(it->second.shape(), (std::vector<size_t>{c.hidden, c.kv_heads * (c.hidden / c.heads)}));

    auto emb = tensors.find("token_embd.weight");
    ASSERT_NE(emb, tensors.end());
    EXPECT_EQ(emb->second.shape(), (std::vector<size_t>{c.hidden, c.vocab}));
}

TEST(GGUFWritTest, ParsesLlamaLikeArchitectureMetadata)
{
    std::mt19937 rng(42);

    struct Case
    {
        const char *model_type;
        int architecture;
        bool partial_rotary;
        float embedding_scale;
    };

    const Case cases[] = {
        {"llama", 0, false, 1.0f},
        {"mistral", 2, false, 1.0f},
        {"mixtral", 4, false, 1.0f},
        {"qwen2moe", 4, false, 1.0f},
        {"gemma", 1, false, 8.0f},
        {"gemma2", 5, false, 8.0f},
        {"phi3", 3, false, 1.0f},
    };

    for (const auto &tc : cases) {
        const auto dir = std::filesystem::temp_directory_path() /
                         ("serius_gguf_arch_" + std::string(tc.model_type));
        const auto out = dir.parent_path() /
                         ("serius_gguf_arch_" + std::string(tc.model_type) + ".gguf");
        rm_rf(dir);
        rm_rf(out);

        TinyCfg c;
        write_hf_dir(dir, c, tc.model_type, false, rng);
        ASSERT_TRUE(io::write_hf_dir_to_gguf(dir.string(), out.string()))
            << tc.model_type;

        EXPECT_EQ(io::gguf_architecture(out.string()), tc.model_type);
        auto cfg = io::gguf_to_model_config(out.string());
        EXPECT_EQ(cfg.architecture, tc.architecture) << tc.model_type;
        EXPECT_EQ(cfg.partial_rotary, tc.partial_rotary) << tc.model_type;
        EXPECT_FLOAT_EQ(cfg.embedding_scale, tc.embedding_scale) << tc.model_type;
        if (std::string(tc.model_type) == "mixtral") {
            EXPECT_TRUE(cfg.moe_enabled);
            EXPECT_EQ(cfg.num_experts, 8u);
            EXPECT_EQ(cfg.top_k, 2u);
        }
        if (std::string(tc.model_type) == "qwen2moe") {
            EXPECT_TRUE(cfg.moe_enabled);
        }

        rm_rf(dir);
        rm_rf(out);
    }
}

TEST(GGUFWritTest, RoundtripIntoLlamaModel)
{
    std::mt19937 rng(7);
    const auto dir = std::filesystem::temp_directory_path() / "serius_ggufw_test2";
    const auto out = dir.parent_path() / "serius_ggufw_test2.gguf";
    rm_rf(dir);
    rm_rf(out);

    TinyCfg c;
    write_hf_dir(dir, c, "qwen2", false, rng);
    ASSERT_TRUE(io::write_hf_dir_to_gguf(dir.string(), out.string()));

    model::LLamaConfig cfg;
    cfg.vocab_size = c.vocab;
    cfg.hidden_size = c.hidden;
    cfg.num_attention_heads = c.heads;
    cfg.num_key_value_heads = c.kv_heads;
    cfg.num_hidden_layers = c.layers;
    cfg.intermediate_size = c.inter;
    cfg.max_position_embeddings = 512;

    model::LLaMAModel model(cfg);
    ASSERT_TRUE(io::load_llama_weights_from_gguf_file(out.string(), &model));

    // embed_tokens must match the HF source values (F16 roundtrip tolerance),
    // not merely be non-zero.
    io::SafetensorsReader hf_reader((dir / "model.safetensors").string());
    Tensor hf_embed = hf_reader.get_tensor("model.embed_tokens.weight");
    const float *emb = model.embed_tokens()->data.data();
    ASSERT_NE(emb, nullptr);
    ASSERT_EQ(model.embed_tokens()->data.size(), hf_embed.size());
    for (size_t i = 0; i < hf_embed.size(); ++i) {
        EXPECT_NEAR(emb[i], hf_embed.data()[i], 2e-3f) << "embed mismatch at " << i;
    }
}

TEST(GGUFWritTest, EmbedsTokenizerMetadata)
{
    std::mt19937 rng(3);
    const auto dir = std::filesystem::temp_directory_path() / "serius_ggufw_test3";
    const auto out = dir.parent_path() / "serius_ggufw_test3.gguf";
    rm_rf(dir);
    rm_rf(out);

    TinyCfg c;
    write_hf_dir(dir, c, "qwen2", true, rng);
    ASSERT_TRUE(io::write_hf_dir_to_gguf(dir.string(), out.string()));

    auto tok = io::load_gguf_tokenizer(out.string());
    ASSERT_TRUE(tok.valid);
    EXPECT_EQ(tok.tokens.size(), 5u);
    EXPECT_EQ(tok.tokens[0], "<s>");
    EXPECT_EQ(tok.tokens[4], "</s>");
    EXPECT_EQ(tok.merges.size(), 1u);
    EXPECT_EQ(tok.merges[0], "a b");
    EXPECT_EQ(tok.bos_token_id, 0);
    EXPECT_EQ(tok.eos_token_id, 4);
    // "</s>" is an added/special token -> type 3
    ASSERT_EQ(tok.token_types.size(), 5u);
    EXPECT_EQ(tok.token_types[4], 3);
}

TEST(GGUFWritTest, TruncatedGgufFailsLoadOnCriticalTensor)
{
    std::mt19937 rng(5);
    const auto dir = std::filesystem::temp_directory_path() / "serius_ggufw_test5";
    const auto out = dir.parent_path() / "serius_ggufw_test5.gguf";
    const auto trunc = dir.parent_path() / "serius_ggufw_test5_trunc.gguf";
    rm_rf(dir);
    rm_rf(out);
    rm_rf(trunc);

    TinyCfg c;
    write_hf_dir(dir, c, "qwen2", false, rng);
    ASSERT_TRUE(io::write_hf_dir_to_gguf(dir.string(), out.string()));

    // Keep header + KV + tensor infos, drop ~70% of the payload section.
    // Tensors whose declared payload no longer fits must not load silently.
    const auto fsize = std::filesystem::file_size(out);
    {
        std::ifstream in(out, std::ios::binary);
        std::ofstream o(trunc, std::ios::binary);
        std::vector<char> buf(static_cast<size_t>(fsize * 30 / 100));
        in.read(buf.data(), static_cast<std::streamsize>(buf.size()));
        o.write(buf.data(), static_cast<std::streamsize>(buf.size()));
    }

    // load_all_tensors must throw on the first critical tensor out of bounds.
    EXPECT_THROW(io::load_all_tensors(trunc.string(), nullptr), std::runtime_error);

    // The model loader must report failure instead of returning a
    // zero/partial-weight model.
    model::LLamaConfig cfg;
    cfg.vocab_size = c.vocab;
    cfg.hidden_size = c.hidden;
    cfg.num_attention_heads = c.heads;
    cfg.num_key_value_heads = c.kv_heads;
    cfg.num_hidden_layers = c.layers;
    cfg.intermediate_size = c.inter;
    model::LLaMAModel model(cfg);
    EXPECT_FALSE(io::load_llama_weights_from_gguf_file(trunc.string(), &model));

    rm_rf(trunc);
}

namespace {

/// Compare every element of a GGUF-loaded tensor against the HF safetensors
/// source. GGUF stores dims reversed but the flat element order is identical
/// to the HF row-major layout (verified for non-permuted tensors; qwen2 arch
/// applies no RoPE permutation).
void expect_tensor_values_match(const core::Tensor &gguf_t, const core::Tensor &hf_t, const char *what)
{
    ASSERT_EQ(gguf_t.size(), hf_t.size()) << what;
    const float *g = gguf_t.data();
    const float *h = hf_t.data();
    for (size_t i = 0; i < hf_t.size(); ++i) {
        EXPECT_FLOAT_EQ(g[i], h[i]) << what << " mismatch at flat index " << i;
    }
}

}  // namespace

TEST(GGUFWritTest, WeightValuesRoundtripF32)
{
    // use_f32 stores tensors losslessly: every value must come back
    // bit-exact, not merely "non-zero".
    std::mt19937 rng(13);
    const auto dir = std::filesystem::temp_directory_path() / "serius_ggufw_f32";
    const auto out = dir.parent_path() / "serius_ggufw_f32.gguf";
    rm_rf(dir);
    rm_rf(out);

    TinyCfg c;
    write_hf_dir(dir, c, "qwen2", false, rng);

    io::GGUFWritOptions opt;
    opt.use_f32 = true;
    ASSERT_TRUE(io::write_hf_dir_to_gguf(dir.string(), out.string(), opt));

    auto tensors = io::load_all_tensors(out.string(), nullptr);
    io::SafetensorsReader reader((dir / "model.safetensors").string());

    auto check = [&](const std::string &gguf_name, const std::string &hf_name) {
        auto it = tensors.find(gguf_name);
        ASSERT_NE(it, tensors.end()) << gguf_name;
        Tensor hf = reader.get_tensor(hf_name);
        expect_tensor_values_match(it->second, hf, gguf_name.c_str());
    };

    check("token_embd.weight", "model.embed_tokens.weight");
    check("output_norm.weight", "model.norm.weight");
    check("blk.0.attn_norm.weight", "model.layers.0.input_layernorm.weight");
    check("blk.0.attn_q.weight", "model.layers.0.self_attn.q_proj.weight");
    check("blk.0.attn_k.weight", "model.layers.0.self_attn.k_proj.weight");
    check("blk.0.attn_v.weight", "model.layers.0.self_attn.v_proj.weight");
    check("blk.0.attn_output.weight", "model.layers.0.self_attn.o_proj.weight");
    check("blk.0.ffn_norm.weight", "model.layers.0.post_attention_layernorm.weight");
    check("blk.0.ffn_gate.weight", "model.layers.0.mlp.gate_proj.weight");
    check("blk.0.ffn_up.weight", "model.layers.0.mlp.up_proj.weight");
    check("blk.0.ffn_down.weight", "model.layers.0.mlp.down_proj.weight");
    check("blk.1.ffn_down.weight", "model.layers.1.mlp.down_proj.weight");

    rm_rf(dir);
    rm_rf(out);
}

TEST(GGUFWritTest, WeightValuesRoundtripF16Bounded)
{
    // Default path stores FP16: values must match within FP16 precision
    // (truncation gives ~1e-3 relative error), and must not be silently
    // dropped or zeroed.
    std::mt19937 rng(17);
    const auto dir = std::filesystem::temp_directory_path() / "serius_ggufw_f16";
    const auto out = dir.parent_path() / "serius_ggufw_f16.gguf";
    rm_rf(dir);
    rm_rf(out);

    TinyCfg c;
    write_hf_dir(dir, c, "qwen2", false, rng);
    ASSERT_TRUE(io::write_hf_dir_to_gguf(dir.string(), out.string()));  // default: F16

    auto tensors = io::load_all_tensors(out.string(), nullptr);
    io::SafetensorsReader reader((dir / "model.safetensors").string());

    const std::pair<const char *, const char *> pairs[] = {
        {"token_embd.weight", "model.embed_tokens.weight"},
        {"blk.0.attn_q.weight", "model.layers.0.self_attn.q_proj.weight"},
        {"blk.0.ffn_down.weight", "model.layers.0.mlp.down_proj.weight"},
    };
    for (const auto &[gname, hname] : pairs) {
        auto it = tensors.find(gname);
        ASSERT_NE(it, tensors.end()) << gname;
        Tensor hf = reader.get_tensor(hname);
        ASSERT_EQ(it->second.size(), hf.size()) << gname;
        for (size_t i = 0; i < hf.size(); ++i) {
            const float want = hf.data()[i];
            const float got = it->second.data()[i];
            EXPECT_NEAR(got, want, 2e-3f) << gname << " index " << i;
        }
    }

    rm_rf(dir);
    rm_rf(out);
}

TEST(GGUFWritTest, LlamaArchPermutesQkRows)
{
    std::mt19937 rng(11);
    const auto dir = std::filesystem::temp_directory_path() / "serius_ggufw_test4";
    const auto out = dir.parent_path() / "serius_ggufw_test4.gguf";
    rm_rf(dir);
    rm_rf(out);

    TinyCfg c;  // hidden=64, heads=4 -> head_dim=16
    write_hf_dir(dir, c, "llama", false, rng);
    ASSERT_TRUE(io::write_hf_dir_to_gguf(dir.string(), out.string()));
    EXPECT_EQ(io::gguf_architecture(out.string()), "llama");

    // Load raw GGUF tensor and compare against the HF source: for llama arch
    // the stored Q rows are RoPE-permuted, so they must differ from HF order.
    auto tensors = io::load_all_tensors(out.string(), nullptr);
    ASSERT_TRUE(tensors.count("blk.0.attn_q.weight"));

    // Load the HF source tensor for comparison.
    io::SafetensorsReader reader((dir / "model.safetensors").string());
    Tensor hf = reader.get_tensor("model.layers.0.self_attn.q_proj.weight");
    ASSERT_EQ(hf.size(), tensors.at("blk.0.attn_q.weight").size());

    // GGUF shape is {in,out} = reversed; data layout row-major [out][in] same
    // element order as HF — only rows permuted for llama.
    const float *g = tensors.at("blk.0.attn_q.weight").data();
    const float *h = hf.data();
    size_t diffs = 0;
    for (size_t i = 0; i < hf.size(); ++i) {
        if (std::fabs(g[i] - h[i]) > 1e-3f) { ++diffs; }
    }
    EXPECT_GT(diffs, 0u) << "llama arch should permute Q rows";

    // And loading through the model path must unpermute back: compare a full
    // row of the loaded q_proj against HF.
    model::LLamaConfig cfg;
    cfg.vocab_size = c.vocab;
    cfg.hidden_size = c.hidden;
    cfg.num_attention_heads = c.heads;
    cfg.num_key_value_heads = c.kv_heads;
    cfg.num_hidden_layers = c.layers;
    cfg.intermediate_size = c.inter;
    model::LLaMAModel model(cfg);
    ASSERT_TRUE(io::load_llama_weights_from_gguf_file(out.string(), &model));

    // The GGUF->model path must unpermute the RoPE row order AND restore the
    // values: model q_proj is stored [in, out] (used as x @ W), i.e. the
    // transpose of the HF [out, in] tensor. Compare element-wise (F16 tol).
    const float *mq = model.layers()[0]->q_proj->data.data();
    ASSERT_NE(mq, nullptr);
    const size_t hsz = c.hidden;
    ASSERT_EQ(model.layers()[0]->q_proj->data.size(), hsz * hsz);
    for (size_t i = 0; i < hsz; ++i) {
        for (size_t j = 0; j < hsz; ++j) {
            EXPECT_NEAR(mq[i * hsz + j], hf.data()[j * hsz + i], 2e-3f)
                << "unpermuted q_proj mismatch at (" << i << "," << j << ")";
        }
    }
}
