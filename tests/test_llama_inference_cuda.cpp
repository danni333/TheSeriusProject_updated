#include <gtest/gtest.h>
#include <iostream>
#include <vector>
#include <cmath>
#include <filesystem>

#include "infer/llama_inference.h"
#include "infer/activation_hook.h"
#if defined(SERIUS_EXPERIMENTAL_INTERPRET)
#include "interpret/inference_capture.h"
#endif
#include "io/hf_llama_loader.h"
#include "io/gguf_loader.h"
#include "transformer/llama_model.h"
#include "tensor/tensor.h"
#include "blas/blas.h"
#include "hal/device.h"
#include "quant/conversions.h"

using namespace serius;
using core::Tensor;
using namespace serius::model;
using namespace serius::infer;

class LLaMAInferenceCUDATest : public ::testing::Test {
protected:
    void SetUp() override {
#ifndef SERIUS_USE_CUDA
        GTEST_SKIP() << "CUDA not enabled";
#endif
    }

    LLamaConfig get_test_config() {
        LLamaConfig cfg;
        cfg.vocab_size = 128;
        cfg.hidden_size = 64;
        cfg.num_attention_heads = 4;
        cfg.num_key_value_heads = 2;  // GQA: exercises kv-head mapping in batched path
        cfg.num_hidden_layers = 2;
        cfg.intermediate_size = 128;
        cfg.rms_norm_eps = 1e-5f;
        return cfg;
    }

    void randomize_model(LLaMAModel& model) {
        auto randomize_node = [](core::autograd::Node* node) {
            for (size_t i = 0; i < node->data.size(); ++i) {
                node->data[i] = static_cast<float>(rand()) / static_cast<float>(RAND_MAX) * 0.2f - 0.1f;
            }
        };

        randomize_node(model.embed_tokens());
        randomize_node(model.norm_weight());
        randomize_node(model.lm_head());

        for (const auto &layer : model.layers()) {
            randomize_node(layer->input_layernorm_weight.get());
            randomize_node(layer->q_proj.get());
            randomize_node(layer->k_proj.get());
            randomize_node(layer->v_proj.get());
            randomize_node(layer->o_proj.get());
            randomize_node(layer->post_attention_layernorm_weight.get());
            randomize_node(layer->gate_proj.get());
            randomize_node(layer->up_proj.get());
            randomize_node(layer->down_proj.get());
        }
    }
};

// llama_forward_inference returns [seq_len, vocab] on the batched-prefill
// paths but only the last position [1, vocab] on the per-token fallback
// (CPU batched prefill is opt-in via SERIUS_PREFILL_BATCH_CPU=1). Reduce any
// of those layouts to the last-position logits row for comparison.
static std::vector<float> last_position_logits(const Tensor &t)
{
    const auto &shape = t.shape();
    if (shape.empty() || t.size() == 0) { return {}; }
    const size_t vocab = shape.back();
    const size_t rows = shape.size() > 1 ? shape[shape.size() - 2] : 1;
    std::vector<float> out(vocab);
    const size_t base = (rows - 1) * vocab;
    for (size_t v = 0; v < vocab; ++v) { out[v] = t[base + v]; }
    return out;
}

static float kv_cache_value(const KVCacheLayer &layer, bool is_key, size_t index)
{
    const Tensor &fp32 = is_key ? layer.k : layer.v;
    if (fp32.size() > index) {
        return fp32[index];
    }
    const auto &fp16 = is_key ? layer.k16 : layer.v16;
    return quant::half_to_float(fp16[index]);
}

TEST_F(LLaMAInferenceCUDATest, PrefillParity) {
    LLamaConfig cfg = get_test_config();
    LLaMAModel model(cfg);
    randomize_model(model);

    size_t seq_len = 8;
    Tensor token_ids({seq_len});
    for (size_t i = 0; i < seq_len; ++i) token_ids[i] = static_cast<float>(i % cfg.vocab_size);

    // CPU Forward
    model.set_device(hal::DeviceType::CPU);
    Tensor cpu_logits = llama_forward_inference(model, token_ids, nullptr);

    // GPU Forward
    model.set_device(hal::DeviceType::CUDA);
    Tensor gpu_logits = llama_forward_inference(model, token_ids, nullptr);

    // Cross-device parity on last-position logits: CPU may take the per-token
    // fallback ([1, vocab]) while GPU runs batched prefill ([seq, vocab]).
    // FP32 accumulation order differs between GPU parallel reductions and CPU
    // sequential FMA chains across multiple layers; observed drift is ~1e-5,
    // so 0.05 still leaves 3 orders of magnitude of headroom.
    const auto cpu_last = last_position_logits(cpu_logits);
    const auto gpu_last = last_position_logits(gpu_logits);
    ASSERT_EQ(cpu_last.size(), gpu_last.size());
    for (size_t i = 0; i < cpu_last.size(); ++i) {
        EXPECT_NEAR(cpu_last[i], gpu_last[i], 0.05f);
    }
}

TEST_F(LLaMAInferenceCUDATest, PrefillThenDecodeParity) {
    LLamaConfig cfg = get_test_config();
    LLaMAModel model(cfg);
    randomize_model(model);
    size_t seq_len = 6;
    Tensor token_ids({seq_len});
    for (size_t i = 0; i < seq_len; ++i) token_ids[i] = static_cast<float>(i % cfg.vocab_size);

    model.set_device(hal::DeviceType::CPU);
    serius::infer::KVCache cpu_cache;
    llama_forward_inference(model, token_ids, &cpu_cache);
    std::vector<Tensor> cpu_logits;
    for (int step = 0; step < 4; ++step) {
        cpu_logits.push_back(llama_forward_single_token(model, 7 + step, seq_len + step, &cpu_cache));
    }

    model.set_device(hal::DeviceType::CUDA);
    // Reset caches: GPU cache tensors were allocated by CPU path on host;
    // force fresh GPU cache by clearing.
    serius::infer::KVCache gpu_cache;
    llama_forward_inference(model, token_ids, &gpu_cache);
    for (int step = 0; step < 4; ++step) {
        Tensor lg = llama_forward_single_token(model, 7 + step, seq_len + step, &gpu_cache);
        ASSERT_EQ(lg.size(), cpu_logits[step].size());
        double max_diff = 0.0;
        for (size_t i = 0; i < lg.size(); ++i) {
            max_diff = std::max(max_diff, static_cast<double>(std::fabs(lg[i] - cpu_logits[step][i])));
        }
        std::cerr << "[decode step " << step << "] max_diff=" << max_diff << "\n";
        // Observed drift is ~1e-6; 1e-3 still allows 1000x headroom.
        EXPECT_LT(max_diff, 1e-3);
    }
}

TEST_F(LLaMAInferenceCUDATest, SingleTokenWithKVCacheParity) {
    LLamaConfig cfg = get_test_config();
    LLaMAModel model(cfg);
    randomize_model(model);

    int token_id = 42;
    const size_t pos = 5;

    // Realistic decode flow: prefill positions 0..pos-1, then decode at pos.
    // Calling single_token(pos=5) on an EMPTY cache is not representative —
    // the CPU path appends at current_len while the GPU path honours pos,
    // so the two caches would legitimately disagree on row placement.
    Tensor prefix_ids({pos});
    for (size_t i = 0; i < pos; ++i) prefix_ids[i] = static_cast<float>(10 + i);

    // CPU with Cache
    model.set_device(hal::DeviceType::CPU);
    serius::infer::KVCache cpu_cache;
    llama_forward_inference(model, prefix_ids, &cpu_cache);
    Tensor cpu_logits = llama_forward_single_token(model, token_id, pos, &cpu_cache);

    // GPU with Cache
    model.set_device(hal::DeviceType::CUDA);
    serius::infer::KVCache gpu_cache;
    llama_forward_inference(model, prefix_ids, &gpu_cache);
    Tensor gpu_logits = llama_forward_single_token(model, token_id, pos, &gpu_cache);

    // Compare logits — same tolerance rationale as PrefillParity
    for (size_t i = 0; i < cpu_logits.size(); ++i) {
        EXPECT_NEAR(cpu_logits[i], gpu_logits[i], 0.05f);
    }
    
    // Compare caches
    for (size_t l = 0; l < cfg.num_hidden_layers; ++l) {
        serius::infer::KVCacheLayer &cl = cpu_cache.layers[l];
        serius::infer::KVCacheLayer &gl = gpu_cache.layers[l];
        gl.k.syncToHost();
        gl.v.syncToHost();
        
        // Only check up to pos+1
        size_t head_dim = cfg.hidden_size / cfg.num_attention_heads;
        size_t kv_dim = cfg.num_key_value_heads * head_dim;
        const size_t cache_elems = (pos + 1) * kv_dim;
        ASSERT_TRUE(cl.k.size() >= cache_elems || cl.k16.size() >= cache_elems);
        ASSERT_TRUE(cl.v.size() >= cache_elems || cl.v16.size() >= cache_elems);
        ASSERT_TRUE(gl.k.size() >= cache_elems || gl.k16.size() >= cache_elems);
        ASSERT_TRUE(gl.v.size() >= cache_elems || gl.v16.size() >= cache_elems);
        for (size_t i = 0; i < (pos + 1) * kv_dim; ++i) {
            EXPECT_NEAR(kv_cache_value(cl, true, i), kv_cache_value(gl, true, i), 0.05f)
                << "layer " << l << " k idx " << i;
            EXPECT_NEAR(kv_cache_value(cl, false, i), kv_cache_value(gl, false, i), 0.05f)
                << "layer " << l << " v idx " << i;
        }
    }
}

TEST_F(LLaMAInferenceCUDATest, GqaBf16PrefillParity) {
    LLamaConfig cfg = get_test_config();
    cfg.hidden_size = 512;
    cfg.num_attention_heads = 8;
    cfg.num_key_value_heads = 2;  // GQA
    cfg.intermediate_size = 1024;
    cfg.vocab_size = 256;
    LLaMAModel model(cfg);
    randomize_model(model);

    // Give the QKV biases non-zero values (Qwen-style).
    auto set_bias = [](core::autograd::Node *n, size_t size) {
        if (n == nullptr) return;
        n->data = core::Tensor({size});
        for (size_t i = 0; i < size; ++i) n->data[i] = 0.01f * static_cast<float>(i % 7);
    };
    for (const auto &layer : model.layers()) {
        set_bias(layer->q_bias.get(), cfg.hidden_size);
        set_bias(layer->k_bias.get(), cfg.num_key_value_heads * (cfg.hidden_size / cfg.num_attention_heads));
        set_bias(layer->v_bias.get(), cfg.num_key_value_heads * (cfg.hidden_size / cfg.num_attention_heads));
    }

    size_t seq_len = 8;
    Tensor token_ids({seq_len});
    for (size_t i = 0; i < seq_len; ++i) token_ids[i] = static_cast<float>(i % cfg.vocab_size);

    model.set_device(hal::DeviceType::CPU);
    Tensor cpu_logits = llama_forward_inference(model, token_ids, nullptr);

    // Emulate the chat path: cast all params to BF16 and move to GPU.
    auto cast_param = [](core::autograd::Node *p) {
        if (p == nullptr) return;
        p->data = p->data.cast(hal::DType::BFloat16);
        p->data.set_device(hal::DeviceType::CUDA);
    };
    cast_param(model.embed_tokens());
    for (const auto &layer : model.layers()) {
        cast_param(layer->input_layernorm_weight.get());
        cast_param(layer->q_proj.get());
        cast_param(layer->k_proj.get());
        cast_param(layer->v_proj.get());
        cast_param(layer->q_bias.get());
        cast_param(layer->k_bias.get());
        cast_param(layer->v_bias.get());
        cast_param(layer->o_proj.get());
        cast_param(layer->post_attention_layernorm_weight.get());
        cast_param(layer->gate_proj.get());
        cast_param(layer->up_proj.get());
        cast_param(layer->down_proj.get());
    }
    cast_param(model.norm_weight());
    cast_param(model.lm_head());

    Tensor gpu_logits = llama_forward_inference(model, token_ids, nullptr);

    const auto cpu_last = last_position_logits(cpu_logits);
    const auto gpu_last = last_position_logits(gpu_logits);
    ASSERT_EQ(cpu_last.size(), gpu_last.size());
    double max_diff = 0.0;
    size_t cpu_am = 0, gpu_am = 0;
    float cpu_mx = -1e30f, gpu_mx = -1e30f;
    for (size_t i = 0; i < cpu_last.size(); ++i) {
        max_diff = std::max(max_diff, static_cast<double>(std::fabs(cpu_last[i] - gpu_last[i])));
        if (cpu_last[i] > cpu_mx) { cpu_mx = cpu_last[i]; cpu_am = i; }
        if (gpu_last[i] > gpu_mx) { gpu_mx = gpu_last[i]; gpu_am = i; }
    }
    std::cerr << "[bf16-gqa] max_diff=" << max_diff << " cpu_argmax=" << cpu_am
              << " gpu_argmax=" << gpu_am << " cpu_max=" << cpu_mx << " gpu_max=" << gpu_mx << "\n";
    // BF16 weights introduce real (but small) drift: observed max_diff is
    // ~1e-3 on logits of magnitude ~0.2. Require both a tight bound and that
    // CPU/GPU agree on the argmax token — a swapped ranking is a real bug
    // even when absolute drift looks small.
    EXPECT_LT(max_diff, 0.05);
    EXPECT_EQ(cpu_am, gpu_am) << "BF16 parity flipped the argmax token";
}

TEST_F(LLaMAInferenceCUDATest, GqaFp16PrefillParity) {
    LLamaConfig cfg = get_test_config();
    cfg.hidden_size = 512;
    cfg.num_attention_heads = 8;
    cfg.num_key_value_heads = 2;
    cfg.intermediate_size = 1024;
    cfg.vocab_size = 256;
    LLaMAModel model(cfg);
    randomize_model(model);

    size_t seq_len = 8;
    Tensor token_ids({seq_len});
    for (size_t i = 0; i < seq_len; ++i) token_ids[i] = static_cast<float>(i % cfg.vocab_size);

    model.set_device(hal::DeviceType::CPU);
    Tensor cpu_logits = llama_forward_inference(model, token_ids, nullptr);

    auto cast_param = [](core::autograd::Node *p) {
        if (p == nullptr) return;
        p->data = p->data.cast(hal::DType::Float16);
        p->data.set_device(hal::DeviceType::CUDA);
    };
    cast_param(model.embed_tokens());
    for (const auto &layer : model.layers()) {
        cast_param(layer->input_layernorm_weight.get());
        cast_param(layer->q_proj.get());
        cast_param(layer->k_proj.get());
        cast_param(layer->v_proj.get());
        cast_param(layer->o_proj.get());
        cast_param(layer->post_attention_layernorm_weight.get());
        cast_param(layer->gate_proj.get());
        cast_param(layer->up_proj.get());
        cast_param(layer->down_proj.get());
    }
    cast_param(model.norm_weight());
    cast_param(model.lm_head());

    Tensor gpu_logits = llama_forward_inference(model, token_ids, nullptr);

    const auto cpu_last = last_position_logits(cpu_logits);
    const auto gpu_last = last_position_logits(gpu_logits);
    ASSERT_EQ(cpu_last.size(), gpu_last.size());
    size_t nan_count = 0;
    double max_diff = 0.0;
    for (size_t i = 0; i < gpu_last.size(); ++i) {
        if (!std::isfinite(gpu_last[i])) { ++nan_count; continue; }
        max_diff = std::max(max_diff, static_cast<double>(std::fabs(cpu_last[i] - gpu_last[i])));
    }
    std::cerr << "[fp16-gqa] nan=" << nan_count << "/" << gpu_last.size()
              << " max_diff=" << max_diff << "\n";
    EXPECT_EQ(nan_count, 0u);
    // FP16 weights: observed drift ~2.5e-4; bound at 0.02 keeps ~80x headroom
    // while still catching a broken cast/matmul path.
    EXPECT_LT(max_diff, 0.02);
}

// Diagnostic: does the batched prefill (seq_len > 1 in one forward) produce
// the same KV cache and last-position logits as the sequential
// single-token path? Run with SERIUS_PREFILL_BATCH_CPU=1 so
// llama_forward_inference takes the CPU batched branch for dense models.
TEST_F(LLaMAInferenceCUDATest, BatchedVsSequentialPrefill) {
    LLamaConfig cfg = get_test_config();
    LLaMAModel model(cfg);
    randomize_model(model);

    const size_t seq_len = 12;
    Tensor token_ids({seq_len});
    for (size_t i = 0; i < seq_len; ++i) token_ids[i] = static_cast<float>(3 + i);

    model.set_device(hal::DeviceType::CPU);

    // Sequential reference: one token at a time.
    serius::infer::KVCache seq_cache;
    Tensor seq_last({0});
    for (size_t i = 0; i < seq_len; ++i) {
        seq_last = llama_forward_single_token(model, static_cast<int>(token_ids[i]), i, &seq_cache);
    }

    // Batched path (requires SERIUS_PREFILL_BATCH_CPU=1 for dense models).
    serius::infer::KVCache batch_cache;
    Tensor batch_logits = llama_forward_inference(model, token_ids, &batch_cache);
    ASSERT_EQ(batch_logits.shape()[0], seq_len);
    const size_t vocab = batch_logits.shape()[1];

    // Compare K cache layer 0, position 5 (mid-sequence).
    const size_t kv_dim = cfg.num_key_value_heads * (cfg.hidden_size / cfg.num_attention_heads);
    ASSERT_TRUE(seq_cache.layers[0].k.size() >= 6 * kv_dim ||
                seq_cache.layers[0].k16.size() >= 6 * kv_dim);
    ASSERT_TRUE(batch_cache.layers[0].k.size() >= 6 * kv_dim ||
                batch_cache.layers[0].k16.size() >= 6 * kv_dim);
    double k_max_diff = 0.0;
    for (size_t d = 0; d < kv_dim; ++d) {
        k_max_diff = std::max(k_max_diff,
            static_cast<double>(std::fabs(kv_cache_value(seq_cache.layers[0], true, 5 * kv_dim + d) -
                                          kv_cache_value(batch_cache.layers[0], true, 5 * kv_dim + d))));
    }
    std::cerr << "[batched-vs-seq] K[0][5] max_diff=" << k_max_diff << "\n";
    // The CPU cache is stored in FP16 by default; allow its rounding error.
    EXPECT_LT(k_max_diff, 1e-3);

    // Compare last-row logits.
    double logit_max_diff = 0.0;
    for (size_t v = 0; v < vocab; ++v) {
        logit_max_diff = std::max(logit_max_diff,
            static_cast<double>(std::fabs(seq_last[v] - batch_logits[(seq_len - 1) * vocab + v])));
    }
    std::cerr << "[batched-vs-seq] last-logits max_diff=" << logit_max_diff << "\n";
    EXPECT_LT(logit_max_diff, 1e-4);
}

// Diagnostic on a REAL GGUF: does batched prefill match sequential decode?
// Requires SERIUS_PREFILL_BATCH_CPU=1 and the model file on disk.
TEST(LLaMARealGGUFTest, BatchedVsSequentialRealModel) {
    const char *env_path = nullptr;
    size_t env_len = 0;
    getenv_s(&env_len, nullptr, 0, "SERIUS_TEST_GGUF");
    std::string env_buf;
    if (env_len > 0) {
        env_buf.resize(env_len);
        getenv_s(&env_len, env_buf.data(), env_buf.size(), "SERIUS_TEST_GGUF");
        env_path = env_buf.c_str();
    }
    const std::string gguf = env_path && env_path[0]
        ? env_path
        : "../models/Qwen2.5-0.5B-Instruct-GGUF/qwen2.5-0.5b-instruct-q4_k_m.gguf";
    if (!std::filesystem::exists(gguf)) { GTEST_SKIP() << "model file missing"; }

    const auto mc = serius::io::gguf_to_model_config(gguf);
    ASSERT_GT(mc.vocab_size, 0u);
    model::LLamaConfig cfg;
    cfg.vocab_size = mc.vocab_size;
    cfg.hidden_size = mc.d_model;
    cfg.num_hidden_layers = mc.n_layers;
    cfg.num_attention_heads = mc.n_heads;
    cfg.num_key_value_heads = mc.n_kv_heads;
    cfg.intermediate_size = mc.d_ff;
    cfg.max_position_embeddings = mc.max_seq_len;
    cfg.rope_theta = mc.rope_theta;
    cfg.rms_norm_eps = mc.rms_norm_eps;

    model::LLaMAModel model(cfg);
    ASSERT_TRUE(serius::io::load_llama_weights_from_gguf_file(gguf, &model));
    model.set_device(hal::DeviceType::CPU);

    // Strip packed-quantized weights so the sequential decode path falls back
    // to the same dense FP32 weights the batched path uses. Packed weights are
    // lossy requants (e.g. Q6_K->Q4_1) and would introduce an expected,
    // unrelated precision gap; this test validates batched math parity.
    for (auto &blk : model.layers()) {
        blk->q_w = {}; blk->k_w = {}; blk->v_w = {}; blk->o_w = {};
        blk->gate_w = {}; blk->up_w = {}; blk->down_w = {};
        blk->qkv_w = {}; blk->gate_up_w = {};
    }
    model.lm_head_q() = {};

    const auto &blk0 = model.layers()[0];
    std::cerr << "[real-gguf] qkv_w=" << blk0->qkv_w.valid() << " o_w=" << blk0->o_w.valid()
              << " gate_up_w=" << blk0->gate_up_w.valid() << " down_w=" << blk0->down_w.valid()
              << " lm_head_t_size=" << model.lm_head_t().size() << "\n";

    const size_t seq_len = 16;
    Tensor token_ids({seq_len});
    for (size_t i = 0; i < seq_len; ++i) token_ids[i] = static_cast<float>(1000 + i);

    KVCache seq_cache;
    Tensor seq_last({0});
    for (size_t i = 0; i < seq_len; ++i) {
        seq_last = llama_forward_single_token(model, static_cast<int>(token_ids[i]), i, &seq_cache);
    }

    KVCache batch_cache;
    Tensor batch_logits = llama_forward_inference(model, token_ids, &batch_cache);
    ASSERT_EQ(batch_logits.shape()[0], seq_len);
    const size_t vocab = batch_logits.shape()[1];

    // Manual reference for layer-0 K at pos 0 (rope is identity there):
    // K = rms_norm(embed[tok]) @ k_proj + k_bias.
    {
        const size_t H = cfg.hidden_size;
        const size_t kvd = cfg.num_key_value_heads * (H / cfg.num_attention_heads);
        const float *emb = model.embed_tokens()->data.data();
        const float *x = emb + 1000 * H;  // token_ids[0] = 1000
        std::vector<float> normed(H), kref(kvd, 0.0f);
        double ss = 0.0;
        for (size_t i = 0; i < H; ++i) ss += double(x[i]) * x[i];
        const float rms = 1.0f / std::sqrt(float(ss / H) + cfg.rms_norm_eps);
        const float *nw = model.layers()[0]->input_layernorm_weight->data.data();
        for (size_t i = 0; i < H; ++i) normed[i] = x[i] * rms * nw[i];
        Tensor xn(normed.data(), {1, H});
        Tensor kn(kref.data(), {1, kvd});
        core::blas::matmul(xn, model.layers()[0]->k_proj->data, kn);
        if (model.layers()[0]->k_bias) {
            const float *b = model.layers()[0]->k_bias->data.data();
            for (size_t i = 0; i < kvd; ++i) kref[i] += b[i];
        }

        double ds = 0, db = 0;
        for (size_t d = 0; d < kvd; ++d) {
            ds = std::max(ds, double(std::fabs(kref[d] - seq_cache.layers[0].k[d])));
            db = std::max(db, double(std::fabs(kref[d] - batch_cache.layers[0].k[d])));
        }
        std::cerr << "[real-gguf] K0 vs manual: seq_diff=" << ds << " batch_diff=" << db << "\n";
    }

    // Bisect: compare K cache layer 0 across all positions.
    const size_t kv_dim = cfg.num_key_value_heads * (cfg.hidden_size / cfg.num_attention_heads);
    double k_max = 0.0, v_max = 0.0;
    for (size_t p = 0; p < seq_len; ++p) {
        double kp = 0.0;
        for (size_t d = 0; d < kv_dim; ++d) {
            kp = std::max(kp, static_cast<double>(std::fabs(
                seq_cache.layers[0].k[p * kv_dim + d] - batch_cache.layers[0].k[p * kv_dim + d])));
            v_max = std::max(v_max, static_cast<double>(std::fabs(
                seq_cache.layers[0].v[p * kv_dim + d] - batch_cache.layers[0].v[p * kv_dim + d])));
        }
        k_max = std::max(k_max, kp);
    }
    std::cerr << "[real-gguf] K max_diff=" << k_max << " V max_diff=" << v_max << "\n";
    // Same check on the LAST layer — divergence there means it accumulates
    // through depth (MLP dense-vs-quant or attention), not just layer 0.
    {
        const size_t last = seq_cache.layers.size() - 1;
        double lk = 0.0;
        for (size_t p = 0; p < seq_len; ++p)
            for (size_t d = 0; d < kv_dim; ++d)
                lk = std::max(lk, double(std::fabs(seq_cache.layers[last].k[p * kv_dim + d] -
                                                   batch_cache.layers[last].k[p * kv_dim + d])));
        std::cerr << "[real-gguf] last-layer K max_diff=" << lk << "\n";
    }

    double max_diff = 0.0;
    size_t seq_arg = 0, batch_arg = 0;
    for (size_t v = 0; v < vocab; ++v) {
        const float a = seq_last[v], b = batch_logits[(seq_len - 1) * vocab + v];
        max_diff = std::max(max_diff, static_cast<double>(std::fabs(a - b)));
        if (a > seq_last[seq_arg]) seq_arg = v;
        if (b > batch_logits[(seq_len - 1) * vocab + batch_arg]) batch_arg = v;
    }
    std::cerr << "[real-gguf] max_diff=" << max_diff
              << " seq_argmax=" << seq_arg << " batch_argmax=" << batch_arg << "\n";
    EXPECT_LT(max_diff, 0.5);
}

#if defined(SERIUS_EXPERIMENTAL_INTERPRET)
TEST_F(LLaMAInferenceCUDATest, CudaPrefillCaptureHooks) {
    LLamaConfig cfg = get_test_config();
    LLaMAModel model(cfg);
    randomize_model(model);
    model.set_device(hal::DeviceType::CUDA);

    const size_t seq_len = 4;
    Tensor token_ids({seq_len});
    for (size_t i = 0; i < seq_len; ++i) {
        token_ids[i] = static_cast<float>(i % cfg.vocab_size);
    }

    interpret::InferenceCapture capture;
    Tensor logits = capture.run(model, token_ids);
    EXPECT_GT(logits.size(), 0);
    EXPECT_EQ(capture.num_layers(), cfg.num_hidden_layers);
    EXPECT_EQ(capture.num_attention_heads(0), cfg.num_attention_heads);

    // Per (layer, head): one attention row per query position; row q has
    // q+1 valid entries summing to ~1 under the causal mask.
    const auto &rows = capture.attention_rows(0, 0);
    ASSERT_EQ(rows.size(), seq_len);
    for (size_t q = 0; q < seq_len; ++q) {
        EXPECT_EQ(rows[q].size(), q + 1);
        double sum = 0.0;
        for (size_t k = 0; k < rows[q].size(); ++k) {
            sum += rows[q][k];
        }
        EXPECT_NEAR(sum, 1.0, 1e-4);
    }
    EXPECT_EQ(capture.hidden_last_position(0).size(), cfg.hidden_size);
}
#endif

namespace {
int g_hook_hidden_calls = 0;
int g_hook_attn_calls = 0;
}  // namespace

TEST_F(LLaMAInferenceCUDATest, CudaDecodeHooksFire) {
    LLamaConfig cfg = get_test_config();
    LLaMAModel model(cfg);
    randomize_model(model);
    model.set_device(hal::DeviceType::CUDA);

    const size_t seq_len = 3;
    Tensor token_ids({seq_len});
    for (size_t i = 0; i < seq_len; ++i) {
        token_ids[i] = static_cast<float>(i % cfg.vocab_size);
    }

    KVCache cache;
    llama_forward_inference(model, token_ids, &cache);  // prefill, hooks off

    g_hook_hidden_calls = 0;
    g_hook_attn_calls = 0;
    ActivationHooks hooks{};
    hooks.layer_hidden = [](int, const float *, size_t, size_t) { ++g_hook_hidden_calls; };
    hooks.attention_row = [](int, int, size_t, const float *, size_t) { ++g_hook_attn_calls; };
    set_activation_hooks(hooks);

    Tensor next = llama_forward_single_token(model, 5, seq_len, &cache);
    clear_activation_hooks();

    EXPECT_GT(next.size(), 0);
    EXPECT_EQ(g_hook_hidden_calls, static_cast<int>(cfg.num_hidden_layers));
    // FP32 model takes the non-fused attention branch: one row per head.
    EXPECT_EQ(g_hook_attn_calls,
              static_cast<int>(cfg.num_hidden_layers * cfg.num_attention_heads));
}

TEST_F(LLaMAInferenceCUDATest, DecodeBatchMatchesSerial) {
    // llama_decode_batch must produce the same logits as calling
    // llama_forward_single_token per sequence — it is the contract the
    // continuous-batching scheduler relies on. Two identical cache pairs
    // on the same model: one decoded serially, one via decode_batch.
    LLamaConfig cfg = get_test_config();
    LLaMAModel model(cfg);
    randomize_model(model);
    model.set_device(hal::DeviceType::CPU);

    constexpr size_t kSeq = 6;
    constexpr int kSteps = 4;
    constexpr int kBatch = 3;

    std::vector<std::vector<KVCache>> cache_pairs(2, std::vector<KVCache>(kBatch));
    std::vector<std::vector<int>> prompts(kBatch, std::vector<int>(kSeq));
    for (int s = 0; s < kBatch; ++s) {
        for (size_t i = 0; i < kSeq; ++i) {
            prompts[s][i] = static_cast<int>((i * 7 + s * 13) % cfg.vocab_size);
        }
        for (int p = 0; p < 2; ++p) {
            Tensor ids({kSeq});
            for (size_t i = 0; i < kSeq; ++i) {
                ids[i] = static_cast<float>(prompts[s][i]);
            }
            llama_forward_inference(model, ids, &cache_pairs[p][s]);
        }
    }

    std::vector<int> cur_token(kBatch);
    std::vector<size_t> cur_pos(kBatch, kSeq);
    for (int s = 0; s < kBatch; ++s) {
        cur_token[s] = (11 + s * 5) % cfg.vocab_size;
    }

    for (int step = 0; step < kSteps; ++step) {
        // Serial reference on cache_pairs[0].
        std::vector<Tensor> serial;
        for (int s = 0; s < kBatch; ++s) {
            serial.push_back(
                llama_forward_single_token(model, cur_token[s], cur_pos[s], &cache_pairs[0][s]));
        }
        // Batched on cache_pairs[1].
        std::vector<KVCache *> batch_ptrs;
        for (int s = 0; s < kBatch; ++s) {
            batch_ptrs.push_back(&cache_pairs[1][s]);
        }
        auto batched = llama_decode_batch(model, cur_token, cur_pos, batch_ptrs);

        ASSERT_EQ(batched.size(), static_cast<size_t>(kBatch));
        for (int s = 0; s < kBatch; ++s) {
            ASSERT_EQ(batched[s].size(), serial[s].size());
            for (size_t v = 0; v < batched[s].size(); ++v) {
                EXPECT_FLOAT_EQ(batched[s][v], serial[s][v]) << "seq " << s << " step " << step
                                                             << " vocab " << v;
            }
        }

        for (int s = 0; s < kBatch; ++s) {
            ++cur_pos[s];
            cur_token[s] = (cur_token[s] + 3 + step) % cfg.vocab_size;
        }
    }
}

TEST(DecodeBatchFusedRealGGUFTest, FusedMatchesSerialOnGPU) {
    // F4a: llama_decode_batch_fused must produce the same logits as the
    // per-slot eager CUDA decoder on a real quantized GGUF fully offloaded
    // to the GPU. Env-gated like BatchedVsSequentialRealModel; also verifies
    // the fused entry point reports itself eligible (otherwise the test
    // would silently exercise only the fallback).
    const char *env_path = nullptr;
    size_t env_len = 0;
    getenv_s(&env_len, nullptr, 0, "SERIUS_TEST_GGUF");
    std::string env_buf;
    if (env_len > 0) {
        env_buf.resize(env_len);
        getenv_s(&env_len, env_buf.data(), env_buf.size(), "SERIUS_TEST_GGUF");
        env_path = env_buf.c_str();
    }
    const std::string gguf = env_path && env_path[0]
        ? env_path
        : "../models/Qwen2.5-0.5B-Instruct-GGUF/qwen2.5-0.5b-instruct-q4_k_m.gguf";
    if (!std::filesystem::exists(gguf)) { GTEST_SKIP() << "model file missing"; }
#ifndef SERIUS_USE_CUDA
    GTEST_SKIP() << "CUDA not enabled";
#endif

    const auto mc = serius::io::gguf_to_model_config(gguf);
    ASSERT_GT(mc.vocab_size, 0u);
    model::LLamaConfig cfg;
    cfg.vocab_size = mc.vocab_size;
    cfg.hidden_size = mc.d_model;
    cfg.num_hidden_layers = mc.n_layers;
    cfg.num_attention_heads = mc.n_heads;
    cfg.num_key_value_heads = mc.n_kv_heads;
    cfg.intermediate_size = mc.d_ff;
    cfg.max_position_embeddings = mc.max_seq_len;
    cfg.rope_theta = mc.rope_theta;
    cfg.rms_norm_eps = mc.rms_norm_eps;

    model::LLaMAModel model(cfg);
    ASSERT_TRUE(serius::io::load_llama_weights_from_gguf_file(gguf, &model));
    ASSERT_TRUE(offload_llama_model_to_gpu(model));
    ASSERT_TRUE(model.embed_tokens()->data.is_gpu());

    constexpr size_t kSeq = 8;
    constexpr int kBatch = 3;
    constexpr int kSteps = 3;

    std::vector<std::vector<KVCache>> cache_pairs(2, std::vector<KVCache>(kBatch));
    for (int p = 0; p < 2; ++p) {
        for (int s = 0; s < kBatch; ++s) {
            Tensor ids({kSeq});
            for (size_t i = 0; i < kSeq; ++i) {
                ids[i] = static_cast<float>(1000 + s * 37 + i * 11);
            }
            llama_forward_inference(model, ids, &cache_pairs[p][s]);
        }
    }

    std::vector<int> cur_token(kBatch);
    std::vector<size_t> cur_pos(kBatch, kSeq);
    for (int s = 0; s < kBatch; ++s) cur_token[s] = 5000 + s * 101;

    for (int step = 0; step < kSteps; ++step) {
        // Eager per-slot reference: decode_batch with M=1 falls through to
        // the single-token CUDA decoder — the exact path the fused kernels
        // must reproduce (no CUDA graph, no batching).
        std::vector<Tensor> serial;
        for (int s = 0; s < kBatch; ++s) {
            const std::vector<int> one_tok{cur_token[s]};
            const std::vector<size_t> one_pos{cur_pos[s]};
            std::vector<KVCache *> one_cache{&cache_pairs[0][s]};
            auto r = llama_decode_batch(model, one_tok, one_pos, one_cache);
            ASSERT_EQ(r.size(), 1u);
            serial.push_back(std::move(r[0]));
        }
        std::vector<KVCache *> batch_ptrs;
        for (int s = 0; s < kBatch; ++s) batch_ptrs.push_back(&cache_pairs[1][s]);
        std::vector<core::Tensor> fused_out;
        ASSERT_TRUE(llama_decode_batch_fused(model, cur_token, cur_pos, batch_ptrs, fused_out))
            << "fused path reported ineligible at step " << step;
        ASSERT_EQ(fused_out.size(), static_cast<size_t>(kBatch));

        for (int s = 0; s < kBatch; ++s) {
            ASSERT_EQ(fused_out[s].size(), serial[s].size());
            double max_diff = 0.0;
            int arg_s = 0, arg_b = 0;
            for (size_t v = 1; v < fused_out[s].size(); ++v) {
                const float a = serial[s][v], b = fused_out[s][v];
                max_diff = std::max(max_diff, static_cast<double>(std::fabs(a - b)));
                if (a > serial[s][arg_s]) arg_s = (int)v;
                if (b > fused_out[s][arg_b]) arg_b = (int)v;
            }
            std::cerr << "[fused-gguf] step=" << step << " seq=" << s
                      << " max_diff=" << max_diff << " argmax serial=" << arg_s
                      << " fused=" << arg_b << "\n";
            // FP16 GEMV reassociation vs the serial kernel: logits should
            // agree closely and argmax must match exactly.
            EXPECT_LT(max_diff, 0.05) << "seq " << s << " step " << step;
            EXPECT_EQ(arg_s, arg_b) << "seq " << s << " step " << step;
        }

        for (int s = 0; s < kBatch; ++s) {
            ++cur_pos[s];
            cur_token[s] = (cur_token[s] + 17 + step) % cfg.vocab_size;
        }
    }
}

TEST(DenseFp16GraphRealGGUFTest, GraphMatchesEagerOnGPU) {
    // Dense FP16 GGUF (no packed layer weights): the CUDA-graph decode path
    // must produce the same logits as the eager single-token decoder. The
    // graph is toggled with llama_set_decode_no_graph — no env juggling.
    const char *env_path = nullptr;
    size_t env_len = 0;
    getenv_s(&env_len, nullptr, 0, "SERIUS_TEST_GGUF_DENSE");
    std::string env_buf;
    if (env_len > 0) {
        env_buf.resize(env_len);
        getenv_s(&env_len, env_buf.data(), env_buf.size(), "SERIUS_TEST_GGUF_DENSE");
        env_path = env_buf.c_str();
    }
    const std::string gguf = env_path && env_path[0]
        ? env_path
        : "../models/Qwen2.5-0.5B-Instruct-GGUF/qwen2.5-0.5b-instruct-fp16.gguf";
    if (!std::filesystem::exists(gguf)) { GTEST_SKIP() << "model file missing"; }
#ifndef SERIUS_USE_CUDA
    GTEST_SKIP() << "CUDA not enabled";
#endif

    const auto mc = serius::io::gguf_to_model_config(gguf);
    ASSERT_GT(mc.vocab_size, 0u);
    model::LLamaConfig cfg;
    cfg.vocab_size = mc.vocab_size;
    cfg.hidden_size = mc.d_model;
    cfg.num_hidden_layers = mc.n_layers;
    cfg.num_attention_heads = mc.n_heads;
    cfg.num_key_value_heads = mc.n_kv_heads;
    cfg.intermediate_size = mc.d_ff;
    cfg.max_position_embeddings = mc.max_seq_len;
    cfg.rope_theta = mc.rope_theta;
    cfg.rms_norm_eps = mc.rms_norm_eps;

    model::LLaMAModel model(cfg);
    ASSERT_TRUE(serius::io::load_llama_weights_from_gguf_file(gguf, &model));
    ASSERT_TRUE(offload_llama_model_to_gpu(model));
    ASSERT_TRUE(model.embed_tokens()->data.is_gpu());

    constexpr size_t kSeq = 8;
    constexpr int kSteps = 4;
    KVCache cache_graph, cache_eager;
    Tensor ids({kSeq});
    for (size_t i = 0; i < kSeq; ++i) ids[i] = static_cast<float>(1000 + i * 11);
    llama_forward_inference(model, ids, &cache_graph);
    llama_forward_inference(model, ids, &cache_eager);

    int cur_token = 5000;
    size_t cur_pos = kSeq;
    double worst_diff = 0.0;
    for (int step = 0; step < kSteps; ++step) {
        Tensor lg = llama_forward_single_token(model, cur_token, cur_pos, &cache_graph);
        llama_set_decode_no_graph(true);
        Tensor le = llama_forward_single_token(model, cur_token, cur_pos, &cache_eager);
        llama_set_decode_no_graph(false);
        ASSERT_EQ(lg.size(), le.size());
        ASSERT_GT(lg.size(), 0u);
        double max_diff = 0.0;
        int arg_g = 0, arg_e = 0;
        for (size_t v = 1; v < lg.size(); ++v) {
            const float a = lg[v], b = le[v];
            max_diff = std::max(max_diff, static_cast<double>(std::fabs(a - b)));
            if (a > lg[arg_g]) arg_g = (int)v;
            if (b > le[arg_e]) arg_e = (int)v;
        }
        worst_diff = std::max(worst_diff, max_diff);
        std::cerr << "[dense-graph] step=" << step << " max_diff=" << max_diff
                  << " argmax graph=" << arg_g << " eager=" << arg_e << "\n";
        EXPECT_LT(max_diff, 0.1) << "step " << step;
        EXPECT_EQ(arg_g, arg_e) << "step " << step;
        ++cur_pos;
        cur_token = (cur_token + 17 + step) % (int)cfg.vocab_size;
    }
    std::cerr << "[dense-graph] worst max_diff=" << worst_diff << "\n";
}

TEST(ChunkedPrefillRealGGUFTest, ContinueMatchesFullPrefillOnGPU) {
    // Chunked continuation prefill: prefix through the normal batched path,
    // suffix through llama_forward_prefill_continue_last (attention over the
    // cached KV). The last-position logits and a follow-up decode step must
    // match a single full batched prefill of the same token sequence.
    const char *env_path = nullptr;
    size_t env_len = 0;
    getenv_s(&env_len, nullptr, 0, "SERIUS_TEST_GGUF");
    std::string env_buf;
    if (env_len > 0) {
        env_buf.resize(env_len);
        getenv_s(&env_len, env_buf.data(), env_buf.size(), "SERIUS_TEST_GGUF");
        env_path = env_buf.c_str();
    }
    const std::string gguf = env_path && env_path[0]
        ? env_path
        : "../models/Qwen2.5-0.5B-Instruct-GGUF/qwen2.5-0.5b-instruct-q4_k_m.gguf";
    if (!std::filesystem::exists(gguf)) { GTEST_SKIP() << "model file missing"; }
#ifndef SERIUS_USE_CUDA
    GTEST_SKIP() << "CUDA not enabled";
#endif

    const auto mc = serius::io::gguf_to_model_config(gguf);
    ASSERT_GT(mc.vocab_size, 0u);
    model::LLamaConfig cfg;
    cfg.vocab_size = mc.vocab_size;
    cfg.hidden_size = mc.d_model;
    cfg.num_hidden_layers = mc.n_layers;
    cfg.num_attention_heads = mc.n_heads;
    cfg.num_key_value_heads = mc.n_kv_heads;
    cfg.intermediate_size = mc.d_ff;
    cfg.max_position_embeddings = mc.max_seq_len;
    cfg.rope_theta = mc.rope_theta;
    cfg.rms_norm_eps = mc.rms_norm_eps;

    model::LLaMAModel model(cfg);
    ASSERT_TRUE(serius::io::load_llama_weights_from_gguf_file(gguf, &model));
    ASSERT_TRUE(offload_llama_model_to_gpu(model));
    ASSERT_TRUE(model.embed_tokens()->data.is_gpu());

    // Prefix + suffix sized so the suffix crosses the 1024-token chunk cap
    // and exercises the multi-chunk loop.
    constexpr size_t kPrefix = 384;
    constexpr size_t kSuffix = 1200;
    constexpr size_t kTotal = kPrefix + kSuffix;

    // Token id at absolute sequence position `pos`: make_ids(start, n)
    // yields the ids for positions [start, start+n) — matching all_ids.
    auto make_ids = [](size_t start, size_t n) {
        Tensor t({n});
        for (size_t i = 0; i < n; ++i) t[i] = static_cast<float>(2000 + (start + i) * 7);
        return t;
    };

    // Reference: one full batched prefill.
    KVCache cache_full;
    Tensor all_ids = make_ids(0, kTotal);
    Tensor ref_logits = llama_forward_inference_last(model, all_ids, &cache_full);
    ASSERT_GT(ref_logits.size(), 0u);

    // Chunked: prefix batched, then suffix via the continuation path.
    KVCache cache_part;
    Tensor prefix_ids = make_ids(0, kPrefix);
    (void)llama_forward_inference_last(model, prefix_ids, &cache_part);
    Tensor suffix_ids = make_ids(kPrefix, kSuffix);
    Tensor cont_logits = llama_forward_prefill_continue_last(model, suffix_ids, &cache_part);
    ASSERT_GT(cont_logits.size(), 0u) << "chunked continuation returned empty";
    ASSERT_EQ(cont_logits.shape(), ref_logits.shape());

    double max_diff = 0.0;
    int arg_ref = 0, arg_cont = 0;
    for (size_t v = 1; v < ref_logits.size(); ++v) {
        const float a = ref_logits[v], b = cont_logits[v];
        max_diff = std::max(max_diff, static_cast<double>(std::fabs(a - b)));
        if (a > ref_logits[arg_ref]) arg_ref = (int)v;
        if (b > cont_logits[arg_cont]) arg_cont = (int)v;
    }
    std::cerr << "[chunked-prefill] logits max_diff=" << max_diff
              << " argmax ref=" << arg_ref << " cont=" << arg_cont << "\n";
    EXPECT_LT(max_diff, 0.1);
    EXPECT_EQ(arg_ref, arg_cont);

    // Per-row logits for the suffix through the chunked impl (all rows)
    // vs the same rows of a full batched prefill — shows which query row
    // diverges.
    {
        KVCache c_rows, c_full_rows;
        Tensor pids = make_ids(0, kPrefix);
        (void)llama_forward_inference_last(model, pids, &c_rows);
        Tensor sids = make_ids(kPrefix, kSuffix);
        Tensor rows_cont = llama_forward_inference(model, sids, &c_rows);  // {suffix, vocab}
        Tensor rows_ref = llama_forward_inference(model, all_ids, &c_full_rows);  // {total, vocab}
        ASSERT_EQ(rows_cont.shape()[0], kSuffix);
        ASSERT_EQ(rows_ref.shape()[0], kTotal);
        double worst = 0.0;
        for (size_t r = 0; r < kSuffix; ++r) {
            double d = 0.0;
            for (size_t v = 0; v < rows_cont.shape()[1]; ++v) {
                d = std::max(d, static_cast<double>(std::fabs(rows_cont[r * rows_cont.shape()[1] + v] -
                                                       rows_ref[(kPrefix + r) * rows_ref.shape()[1] + v])));
            }
            worst = std::max(worst, d);
        }
        std::cerr << "[chunked-prefill] worst row max_diff=" << worst << "\n";
        EXPECT_LT(worst, 0.1);
    }

    // Single-token continuation through the chunked impl path (seq_len=1,
    // pos_begin=128) vs the decode path on an identical cache — isolates
    // whether the chunked attention core is correct.
    {
        Tensor two({2});
        two[0] = 4242.0f;
        two[1] = 5151.0f;
        KVCache c_a, c_b;
        llama_forward_inference_last(model, all_ids, &c_a);
        llama_forward_inference_last(model, all_ids, &c_b);
        Tensor la = llama_forward_inference_last(model, two, &c_a);  // chunked seq=2
        (void)llama_forward_single_token(model, 4242, (int)kTotal, &c_b);  // decode step 1
        Tensor lb = llama_forward_single_token(model, 5151, (int)kTotal + 1, &c_b);  // decode step 2
        ASSERT_GT(la.size(), 0u);
        ASSERT_EQ(la.size(), lb.size());
        double d1 = 0.0;
        int a1 = 0, b1 = 0;
        for (size_t v = 1; v < la.size(); ++v) {
            d1 = std::max(d1, static_cast<double>(std::fabs(la[v] - lb[v])));
            if (la[v] > la[a1]) a1 = (int)v;
            if (lb[v] > lb[b1]) b1 = (int)v;
        }
        std::cerr << "[chunked-prefill] seq2 max_diff=" << d1 << " argmax " << a1 << " vs " << b1 << "\n";
    }

    // The caches must hold identical state: one decode step on each.
    const int tok = 7000;
    const size_t pos = kTotal;
    Tensor dec_ref = llama_forward_single_token(model, tok, pos, &cache_full);
    Tensor dec_cont = llama_forward_single_token(model, tok, pos, &cache_part);
    ASSERT_EQ(dec_ref.size(), dec_cont.size());
    double dec_diff = 0.0;
    for (size_t v = 1; v < dec_ref.size(); ++v) {
        dec_diff = std::max(dec_diff, static_cast<double>(std::fabs(dec_ref[v] - dec_cont[v])));
    }
    std::cerr << "[chunked-prefill] decode-step max_diff=" << dec_diff << "\n";
    EXPECT_LT(dec_diff, 0.1);
}

int main(int argc, char **argv) {
    // These tests exercise the CPU batched prefill path; it is opt-in at
    // runtime (ctest also sets it via ENVIRONMENT in tests/CMakeLists.txt).
#ifdef _WIN32
    _putenv("SERIUS_PREFILL_BATCH_CPU=1");
#else
    setenv("SERIUS_PREFILL_BATCH_CPU", "1", 1);
#endif
    ::testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
