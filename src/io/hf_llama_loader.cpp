#include "hf_llama_loader.h"

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <psapi.h>
#endif

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <nlohmann/json.hpp>
#include <numeric>
#include <sstream>
#include <string>
#include <vector>

#include "../transformer/llama_model.h"
#include "gguf_loader.h"
#include "safetensors_loader.h"

namespace fs = std::filesystem;

namespace serius {
namespace io {

namespace {

/**
 * @brief Parses the LLaMA configuration from a JSON object.
 */
model::LLamaConfig parse_llama_config(const nlohmann::json &json_data)
{
    model::LLamaConfig llama_cfg;
    llama_cfg.vocab_size = json_data.value("vocab_size", llama_cfg.vocab_size);
    llama_cfg.hidden_size = json_data.value("hidden_size", llama_cfg.hidden_size);
    llama_cfg.num_attention_heads = json_data.value("num_attention_heads", llama_cfg.num_attention_heads);
    llama_cfg.num_key_value_heads = json_data.value("num_key_value_heads", llama_cfg.num_attention_heads);
    llama_cfg.num_hidden_layers =
        json_data.value("num_hidden_layers", json_data.value("num_layers", llama_cfg.num_hidden_layers));
    llama_cfg.intermediate_size = json_data.value("intermediate_size", llama_cfg.intermediate_size);
    llama_cfg.head_dim = json_data.value("head_dim", llama_cfg.head_dim);
    llama_cfg.max_position_embeddings = json_data.value("max_position_embeddings", llama_cfg.max_position_embeddings);
    llama_cfg.rms_norm_eps = json_data.value("rms_norm_eps", llama_cfg.rms_norm_eps);
    llama_cfg.rope_theta = json_data.value("rope_theta", llama_cfg.rope_theta);
    llama_cfg.rotary_dimension_count = json_data.value("rope_dimension_count", llama_cfg.rotary_dimension_count);
    float partial_rotary_factor = json_data.value("partial_rotary_factor", 1.0F);
    if (json_data.contains("rope_parameters") && json_data["rope_parameters"].is_object()) {
        partial_rotary_factor =
            json_data["rope_parameters"].value("partial_rotary_factor", partial_rotary_factor);
    }
    if (partial_rotary_factor < 1.0F && llama_cfg.rotary_dimension_count == 0) {
        const size_t head_dim =
            llama_cfg.head_dim > 0 ? llama_cfg.head_dim : llama_cfg.hidden_size / llama_cfg.num_attention_heads;
        llama_cfg.rotary_dimension_count = static_cast<size_t>(static_cast<float>(head_dim) * partial_rotary_factor);
    }
    llama_cfg.partial_rotary = llama_cfg.rotary_dimension_count > 0 &&
                               llama_cfg.rotary_dimension_count <
                                   (llama_cfg.head_dim > 0
                                        ? llama_cfg.head_dim
                                        : llama_cfg.hidden_size / llama_cfg.num_attention_heads);
    const std::string model_type = json_data.value("model_type", std::string());
    if (model_type == "gemma") {
        llama_cfg.architecture = model::ModelArchitecture::kGemma;
        llama_cfg.norm_weight_offset = 1.0f;
        llama_cfg.embedding_scale = std::sqrt(static_cast<float>(llama_cfg.hidden_size));
    } else if (model_type == "gemma2") {
        llama_cfg.architecture = model::ModelArchitecture::kGemma2;
        llama_cfg.norm_weight_offset = 1.0f;
        llama_cfg.embedding_scale = std::sqrt(static_cast<float>(llama_cfg.hidden_size));
    } else if (model_type == "phi3") {
        llama_cfg.architecture = model::ModelArchitecture::kPhi;
    }
    return llama_cfg;
}

/**
 * @brief Transposes a matrix from HuggingFace format to the format used by the C++ engine.
 */
void transpose_hf_to_cpp(const float *src_buffer, float *dst_buffer, size_t num_rows, size_t num_cols)
{
    for (size_t r_idx = 0; r_idx < num_rows; ++r_idx) {
        for (size_t c_idx = 0; c_idx < num_cols; ++c_idx) {
            dst_buffer[(c_idx * num_rows) + r_idx] = src_buffer[(r_idx * num_cols) + c_idx];
        }
    }
}

/**
 * @brief GGUF (llama arch) stores attn_q/attn_k output dims permuted for RoPE:
 * within each head, RoPE pairs sit adjacent - GGUF[2j] = HF[j],
 * GGUF[2j+1] = HF[j + head_dim/2] - while HF uses rotate-half pairs
 * (j, j + head_dim/2). This reorders each row's out-features back to HF
 * ordering (inverse of the llama.cpp convert-time permute).
 * Buffer layout: [in_dim][out_dim] row-major; out_dim = n_heads * head_dim.
 */
void unpermute_gguf_rope_heads(float *weights, size_t in_dim, size_t out_dim, size_t head_dim)
{
    if (head_dim < 2 || (head_dim % 2) != 0 || out_dim % head_dim != 0) {
        return;
    }
    const size_t half = head_dim / 2;
    const size_t n_heads = out_dim / head_dim;
    std::vector<float> tmp(head_dim);
    for (size_t i = 0; i < in_dim; ++i) {
        float *row = weights + (i * out_dim);
        for (size_t h = 0; h < n_heads; ++h) {
            float *seg = row + (h * head_dim);
            for (size_t s = 0; s < head_dim; ++s) {
                // HF position s <- GGUF slot: first half reads even slots,
                // second half reads odd slots (adjacent RoPE pairs).
                const size_t src = (s < half) ? (2 * s) : (2 * (s - half) + 1);
                tmp[s] = seg[src];
            }
            std::copy(tmp.begin(), tmp.end(), seg);
        }
    }
}

/**
 * @brief Copies a single parameter from a safetensors file into a destination buffer.
 */
bool copy_into_param(SafetensorsFile &safetensors_file, const std::string &param_name, float *destination,
                     size_t expected_size, bool should_transpose)
{
    auto found_tensor = safetensors_file.tensors().find(param_name);
    if (found_tensor == safetensors_file.tensors().end()) {
        return false;
    }
    const auto &metadata = found_tensor->second;
    size_t actual_element_count = 1;
    for (int64_t dim : metadata.shape) {
        actual_element_count *= static_cast<size_t>(dim);
    }
    if (actual_element_count != expected_size) {
        return false;
    }
    if (!should_transpose) {
        return safetensors_file.copy_tensor_to_float(param_name, destination, expected_size);
    }
    std::vector<float> tmp_buffer(expected_size);
    if (!safetensors_file.copy_tensor_to_float(param_name, tmp_buffer.data(), expected_size)) {
        return false;
    }
    size_t rows = static_cast<size_t>(metadata.shape[0]);
    size_t cols = static_cast<size_t>(metadata.shape[1]);
    transpose_hf_to_cpp(tmp_buffer.data(), destination, rows, cols);
    return true;
}

/**
 * @brief Copies a parameter with Tensor Parallel (TP) splitting.
 */
bool copy_into_param_tp(SafetensorsFile &safetensors_file, const std::string &param_name, float *destination,
                        size_t expected_local_size, bool should_transpose_after_slice, int current_tp_rank,
                        int total_tp_size, bool is_column_parallel)
{
    if (total_tp_size <= 1) {
        return copy_into_param(safetensors_file, param_name, destination, expected_local_size,
                               should_transpose_after_slice);
    }

    auto found_tensor = safetensors_file.tensors().find(param_name);
    if (found_tensor == safetensors_file.tensors().end()) {
        return false;
    }
    const auto &metadata = found_tensor->second;
    if (metadata.shape.size() != 2) {
        return false;
    }

    size_t rows = static_cast<size_t>(metadata.shape[0]);
    size_t cols = static_cast<size_t>(metadata.shape[1]);
    size_t full_size = rows * cols;
    if (full_size == 0) {
        return false;
    }

    std::vector<float> tmp_full(full_size);
    if (!safetensors_file.copy_tensor_to_float(param_name, tmp_full.data(), full_size)) {
        return false;
    }

    std::vector<float> math_full(full_size);
    if (should_transpose_after_slice) {
        transpose_hf_to_cpp(tmp_full.data(), math_full.data(), rows, cols);
        std::swap(rows, cols);
    } else {
        math_full = std::move(tmp_full);
    }

    size_t local_rows = is_column_parallel ? rows : (rows / static_cast<size_t>(total_tp_size));
    size_t local_cols = is_column_parallel ? (cols / static_cast<size_t>(total_tp_size)) : cols;
    if (expected_local_size != local_rows * local_cols) {
        return false;
    }

    size_t r_start = is_column_parallel ? 0 : (static_cast<size_t>(current_tp_rank) * local_rows);
    size_t c_start = is_column_parallel ? (static_cast<size_t>(current_tp_rank) * local_cols) : 0;

    for (size_t r_idx = 0; r_idx < local_rows; ++r_idx) {
        for (size_t c_idx = 0; c_idx < local_cols; ++c_idx) {
            destination[(r_idx * local_cols) + c_idx] = math_full[((r_start + r_idx) * cols) + (c_start + c_idx)];
        }
    }
    return true;
}

/**
 * @brief Helper to load a range of layers for the current pipeline stage.
 */
size_t load_layers_in_range(SafetensorsFile &safetensors_file, model::LLaMAModel *model, size_t start, size_t end)
{
    const model::LLamaConfig &cfg = model->config();
    const auto &topo = model->topology();
    const int tp_rank = topo.tp_rank;
    const int tp_size = topo.tp_size > 0 ? topo.tp_size : 1;
    const size_t tp_size_sz = static_cast<size_t>(tp_size);

    const size_t hidden = cfg.hidden_size;
    const size_t head_dim = model::attention_head_dim(cfg);
    const size_t local_q_dim = (cfg.num_attention_heads * head_dim) / tp_size_sz;
    const size_t local_kv_dim = (cfg.num_key_value_heads * head_dim) / tp_size_sz;
    const size_t local_inter = cfg.intermediate_size / tp_size_sz;

    size_t copied = 0;
    for (size_t l_idx = start; l_idx < end; ++l_idx) {
        size_t local_idx = l_idx - start;
        model::LLaMABlock *block = model->layers()[local_idx].get();
        std::string layer_prefix = "model.layers." + std::to_string(l_idx) + ".";

        // Mandatory weights (9/layer) counted for coverage; q/k/v biases are
        // optional (many HF models ship without them) and not counted.
        copied += copy_into_param(safetensors_file, layer_prefix + "input_layernorm.weight",
                                  block->input_layernorm_weight->data.data(), hidden, false) ? 1 : 0;
        copied += copy_into_param_tp(safetensors_file, layer_prefix + "self_attn.q_proj.weight",
                                     block->q_proj->data.data(), hidden * local_q_dim, true, tp_rank, tp_size,
                                     true) ? 1 : 0;
        copied += copy_into_param_tp(safetensors_file, layer_prefix + "self_attn.k_proj.weight",
                                     block->k_proj->data.data(), hidden * local_kv_dim, true, tp_rank, tp_size,
                                     true) ? 1 : 0;
        copied += copy_into_param_tp(safetensors_file, layer_prefix + "self_attn.v_proj.weight",
                                     block->v_proj->data.data(), hidden * local_kv_dim, true, tp_rank, tp_size,
                                     true) ? 1 : 0;
        copy_into_param(safetensors_file, layer_prefix + "self_attn.q_proj.bias", block->q_bias->data.data(),
                        local_q_dim, false);
        copy_into_param(safetensors_file, layer_prefix + "self_attn.k_proj.bias", block->k_bias->data.data(),
                        local_kv_dim, false);
        copy_into_param(safetensors_file, layer_prefix + "self_attn.v_proj.bias", block->v_bias->data.data(),
                        local_kv_dim, false);
        copied += copy_into_param_tp(safetensors_file, layer_prefix + "self_attn.o_proj.weight",
                                     block->o_proj->data.data(), local_q_dim * hidden, true, tp_rank, tp_size,
                                     false) ? 1 : 0;
        copied += copy_into_param(safetensors_file, layer_prefix + "post_attention_layernorm.weight",
                                  block->post_attention_layernorm_weight->data.data(), hidden, false) ? 1 : 0;
        copied += copy_into_param_tp(safetensors_file, layer_prefix + "mlp.gate_proj.weight",
                                     block->gate_proj->data.data(), hidden * local_inter, true, tp_rank, tp_size,
                                     true) ? 1 : 0;
        copied += copy_into_param_tp(safetensors_file, layer_prefix + "mlp.up_proj.weight",
                                     block->up_proj->data.data(), hidden * local_inter, true, tp_rank, tp_size,
                                     true) ? 1 : 0;
        copied += copy_into_param_tp(safetensors_file, layer_prefix + "mlp.down_proj.weight",
                                     block->down_proj->data.data(), local_inter * hidden, true, tp_rank, tp_size,
                                     false) ? 1 : 0;
    }
    return copied;
}

/**
 * @brief Builds the transposed lm_head [vocab, hidden] used by the fast
 * row-major GEMV decode path. lm_head param layout is [hidden, vocab].
 */
void build_lm_head_t(model::LLaMAModel *model)
{
    if (model->lm_head() == nullptr) {
        return;
    }
    const size_t vocab = model->config().vocab_size;
    const size_t hidden = model->config().hidden_size;
    core::Tensor &dst = model->lm_head_t();
    dst = core::Tensor({vocab, hidden});
    const float *src = model->lm_head()->data.data();
    float *d = dst.data();
#pragma omp parallel for schedule(static)
    for (int64_t j = 0; j < static_cast<int64_t>(vocab); ++j) {
        const size_t jj = static_cast<size_t>(j);
        for (size_t i = 0; i < hidden; ++i) {
            d[jj * hidden + i] = src[i * vocab + jj];
        }
    }
}

// fp32 -> fp16 (round-to-nearest would be nicer; truncation error <0.1% is
// fine for block scales).
inline uint16_t f32_to_f16(float f)
{
    uint32_t x;
    std::memcpy(&x, &f, sizeof(x));
    const uint32_t sign = (x >> 16) & 0x8000u;
    const int exp = static_cast<int>((x >> 23) & 0xFFu) - 127 + 15;
    const uint32_t mant = x & 0x7FFFFFu;
    if (exp <= 0) {
        return static_cast<uint16_t>(sign);
    }
    if (exp >= 31) {
        return static_cast<uint16_t>(sign | 0x7C00u);
    }
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | (mant >> 13));
}

/**
 * @brief Quantizes an [N, K] row-major fp32 matrix into ggml-style Q4_0 blocks
 * (fp16 scale + 32 x 4-bit, w = (nib - 8) * d). Used to shrink large non-Q4
 * tensors such as a Q8_0 token_embd reused as lm_head.
 */
quant::QuantWeight quantize_fp32_to_q40(const float *w, size_t N, size_t K)
{
    quant::QuantWeight q;
    q.type = quant::QuantType::Q4_0;
    q.in = K;
    q.out = N;
    const size_t bpr = (K + 31) / 32;
    q.bytes.resize(N * bpr * 18);
#pragma omp parallel for schedule(static)
    for (int64_t r = 0; r < static_cast<int64_t>(N); ++r) {
        uint8_t *row = q.bytes.data() + static_cast<size_t>(r) * bpr * 18;
        const float *src = w + static_cast<size_t>(r) * K;
        for (size_t b = 0; b < bpr; ++b) {
            float amax = 0.0F;
            for (size_t e = 0; e < 32; ++e) {
                const size_t idx = b * 32 + e;
                const float v = (idx < K) ? src[idx] : 0.0F;
                amax = std::max(amax, std::fabs(v));
            }
            const float d = (amax > 0.0F) ? (amax / 7.0F) : 1e-8F;
            uint8_t *blk = row + b * 18;
            blk[0] = static_cast<uint8_t>(f32_to_f16(d) & 0xFF);
            blk[1] = static_cast<uint8_t>(f32_to_f16(d) >> 8);
            for (size_t j = 0; j < 16; ++j) {
                int n0 = 8, n1 = 8;
                const size_t i0 = b * 32 + j;
                const size_t i1 = b * 32 + j + 16;
                if (i0 < K) {
                    int qq = static_cast<int>(std::lrint(src[i0] / d));
                    qq = std::max(-8, std::min(7, qq));
                    n0 = qq + 8;
                }
                if (i1 < K) {
                    int qq = static_cast<int>(std::lrint(src[i1] / d));
                    qq = std::max(-8, std::min(7, qq));
                    n1 = qq + 8;
                }
                blk[2 + j] = static_cast<uint8_t>(n0 | (n1 << 4));
            }
        }
    }
    return q;
}

/**
 * @brief Loads tensors from a single safetensors file into the model.
 */
bool load_one_file_into_model(SafetensorsFile &safetensors_file, model::LLaMAModel *model,
                              size_t *copied_out, size_t *expected_out)
{
    size_t copied = 0;
    size_t expected = 0;
    const model::LLamaConfig &cfg = model->config();
    const auto &topo = model->topology();
    const int pp_rank = topo.pp_rank;
    const int pp_size = topo.pp_size > 0 ? topo.pp_size : 1;
    const size_t layers_per_stage = cfg.num_hidden_layers / static_cast<size_t>(pp_size);
    const size_t start_layer = static_cast<size_t>(pp_rank) * layers_per_stage;
    size_t end_layer = start_layer + layers_per_stage;
    if (pp_rank == pp_size - 1) {
        end_layer = cfg.num_hidden_layers;
    }

    // Emeddings (Stage 0)
    if (model->embed_tokens() != nullptr) {
        expected += 1;
        copied += copy_into_param(safetensors_file, "model.embed_tokens.weight", model->embed_tokens()->data.data(),
                                  cfg.vocab_size * cfg.hidden_size, false) ? 1 : 0;
    }

    // Layers (Current PP stage)
    expected += (end_layer - start_layer) * 9;  // 9 mandatory weight tensors per layer
    copied += load_layers_in_range(safetensors_file, model, start_layer, end_layer);

    // Final Norm & Head (Last stage)
    if (model->norm_weight() != nullptr) {
        expected += 1;
        copied += copy_into_param(safetensors_file, "model.norm.weight", model->norm_weight()->data.data(),
                                  cfg.hidden_size, false) ? 1 : 0;
    }

    if (model->lm_head() != nullptr) {
        expected += 1;
        bool lm_head_filled = false;
        if (safetensors_file.tensors().count("lm_head.weight") > 0) {
            lm_head_filled = copy_into_param(safetensors_file, "lm_head.weight", model->lm_head()->data.data(),
                                             cfg.vocab_size * cfg.hidden_size, true);
        } else if (safetensors_file.tensors().count("model.embed_tokens.weight") > 0) {
            lm_head_filled = copy_into_param(safetensors_file, "model.embed_tokens.weight",
                                             model->lm_head()->data.data(), cfg.vocab_size * cfg.hidden_size, true);
        }
        if (lm_head_filled) {
            copied += 1;
            build_lm_head_t(model);
        }
    }
    if (copied_out) *copied_out = copied;
    if (expected_out) *expected_out = expected;
    return true;
}

}  // namespace

model::LLamaConfig load_llama_config(const std::string &config_path)
{
    std::ifstream config_file(config_path);
    if (!config_file) {
        return model::LLamaConfig{};
    }
    std::stringstream buffer;
    buffer << config_file.rdbuf();
    try {
        auto json_data = nlohmann::json::parse(buffer.str());
        return parse_llama_config(json_data);
    }
    catch (const std::exception &e) {
        std::cerr << "[Loader] Failed to parse config JSON (" << config_path << "): " << e.what()
                  << " — using default config\n";
        return model::LLamaConfig{};
    }
}

bool load_llama_weights_from_file(const std::string &safetensors_path, model::LLaMAModel *model)
{
    if (model == nullptr) {
        return false;
    }
    SafetensorsFile safetensors_file;
    if (!load_safetensors(safetensors_path, &safetensors_file)) {
        return false;
    }
    size_t copied = 0, expected = 0;
    load_one_file_into_model(safetensors_file, model, &copied, &expected);
    // A single-file load must cover (nearly) the whole stage: a file matching
    // no/few tensors would otherwise publish random weights as "loaded".
    return copied > 0 && copied * 10 >= expected * 9;  // >=90% coverage
}

// ---------------------------------------------------------------------------
namespace {

void memprof(const char *tag)
{
#if defined(_WIN32)
    char buf[8];
    size_t blen = 0;
    if (getenv_s(&blen, buf, sizeof(buf), "SERIUS_MEMPROF") != 0 || blen == 0) {
        return;
    }
    PROCESS_MEMORY_COUNTERS_EX pmc{};
    if (GetProcessMemoryInfo(GetCurrentProcess(), reinterpret_cast<PROCESS_MEMORY_COUNTERS *>(&pmc), sizeof(pmc))) {
        std::cerr << "[memprof] " << tag << ": private=" << (pmc.PrivateUsage / 1073741824.0)
                  << " GiB ws=" << (pmc.WorkingSetSize / 1073741824.0) << " GiB\n";
    }
#else
    (void)tag;
#endif
}

// True when the model was constructed with deferred (packed-only) params —
// its big projection tensors are empty and can only be filled by packed
// QuantWeights, never by dense FP32 copies.
bool model_params_deferred(const model::LLaMAModel *model)
{
    if (model == nullptr || model->layers().empty()) {
        return false;
    }
    const auto &l0 = model->layers().front();
    return l0->q_proj != nullptr && l0->q_proj->data.size() == 0;
}

}  // namespace

// GGUF loader: dequantise all tensors and map them into the LLaMAModel using
// the same safetensors-compatible naming convention (HF layout).
// ---------------------------------------------------------------------------
bool load_llama_weights_from_gguf_file(const std::string &gguf_path, model::LLaMAModel *model)
{
    if (model == nullptr) {
        return false;
    }

    std::cout << "[Loader] Detected GGUF file: " << gguf_path << "\n";
    std::unordered_map<std::string, quant::QuantWeight> qmap;
    std::unordered_map<std::string, core::Tensor> tensors;
    try {
        tensors = io::load_all_tensors(gguf_path, &qmap);
    }
    catch (const std::exception &e) {
        std::cerr << "[Loader] GGUF load failed for " << gguf_path << ": " << e.what() << "\n";
        return false;
    }
    if (tensors.empty()) {
        std::cerr << "[Loader] GGUF: no tensors loaded from " << gguf_path << "\n";
        return false;
    }
    memprof("gguf-tensors-loaded");

    const model::LLamaConfig &cfg = model->config();
    const auto &topo = model->topology();
    if (topo.tp_size > 1) {
        // GGUF tensors are loaded whole and fused into QuantWeight rows
        // (qkv_w / gate_up_w) — there is no safe way to row-shard them per
        // TP rank today. Fail explicitly instead of overflowing the
        // sharded param buffers. Use safetensors for TP launches.
        std::cerr << "[Loader] GGUF + tensor parallelism (tp_size=" << topo.tp_size
                  << ") is not supported — use safetensors weights or pipeline parallelism\n";
        return false;
    }
    const size_t vocab_size = cfg.vocab_size;
    const size_t hidden = cfg.hidden_size;
    const size_t num_layers = cfg.num_hidden_layers;
    const size_t inter_size =
        cfg.moe_expert_intermediate_size > 0 ? cfg.moe_expert_intermediate_size : cfg.intermediate_size;
    const size_t shared_inter_size =
        cfg.moe_shared_intermediate_size > 0 ? cfg.moe_shared_intermediate_size : inter_size;
    const bool has_moe_shared_expert = cfg.moe_shared_intermediate_size > 0;
    const size_t head_dim = model::attention_head_dim(cfg);
    const size_t q_dim = cfg.num_attention_heads * head_dim;
    const size_t kv_dim = cfg.num_key_value_heads * head_dim;

    // Packed-only GGUF weights: env override or automatic RAM-based decision
    // (io::gguf_packed_only_for — must agree with load_all_tensors above).
    // Dense FP32 projection copies are skipped at load and released after
    // quant setup. See the release block near the end of this function.
    const bool packed_only = io::gguf_packed_only_for(gguf_path);
    if (!packed_only && model_params_deferred(model)) {
        // Deferred params only accept packed weights; a dense load would
        // write into empty tensors. Only reachable with mixed GGUF dirs.
        std::cerr << "[Loader] GGUF: deferred packed-only params cannot accept dense weights from "
                  << gguf_path << "\n";
        return false;
    }

    // Pipeline parallelism: this rank owns global layers
    // [pp_start, pp_start + local layer count).
    const int pp_rank = topo.pp_rank;
    const int pp_size = topo.pp_size > 0 ? topo.pp_size : 1;
    const size_t pp_layers_per_stage = num_layers / static_cast<size_t>(pp_size);
    const size_t pp_start = static_cast<size_t>(pp_rank) * pp_layers_per_stage;

    // Helper: copy or transpose a dequantised float tensor from the map into a raw buffer.
    auto copy_tensor = [&](const std::string &name, float *dst, size_t rows, size_t cols, bool should_transpose,
                           bool allow_prefix = false) -> bool {
        auto it = tensors.find(name);
        if (it == tensors.end()) {
            return false;
        }
        const core::Tensor &t = it->second;
        size_t expected = rows * cols;
        size_t numel = 1;
        for (size_t d : t.shape()) numel *= d;
        // Some GGUFs pad the vocabulary (e.g. Qwen 151665 -> 151936); the
        // padding sits at the end, so a larger tensor can be safely truncated.
        if (numel > expected && allow_prefix) {
            numel = expected;
        }
        if (numel != expected) {
            std::cerr << "[Loader] GGUF: shape mismatch for '" << name << "' expected=" << expected << " got=" << numel
                      << "\n";
            return false;
        }
        if (!should_transpose) {
            std::copy(t.data(), t.data() + numel, dst);
        } else {
            transpose_hf_to_cpp(t.data(), dst, rows, cols);
        }
        return true;
    };
    auto split_fused_tensor = [&](const std::vector<std::string> &names, const std::vector<float *> &dsts,
                                  const std::vector<size_t> &out_dims, size_t in_dim) -> bool {
        for (const std::string &name : names) {
            auto it = tensors.find(name);
            if (it == tensors.end()) {
                continue;
            }
            const core::Tensor &tensor = it->second;
            const size_t total_out = std::accumulate(out_dims.begin(), out_dims.end(), size_t{0});
            const size_t expected = total_out * in_dim;
            if (tensor.size() != expected) {
                std::cerr << "[Loader] GGUF: shape mismatch for fused tensor '" << name << "' expected=" << expected
                          << " got=" << tensor.size() << "\n";
                return false;
            }
            size_t row_offset = 0;
            for (size_t i = 0; i < out_dims.size(); ++i) {
                transpose_hf_to_cpp(tensor.data() + row_offset * in_dim, dsts[i], out_dims[i], in_dim);
                row_offset += out_dims[i];
            }
            return true;
        }
        return false;
    };

    // Tensors the model cannot run without. A GGUF that lacks one of these
    // (unsupported dtype skipped by load_all_tensors, truncated file, wrong
    // arch) must fail the load instead of silently leaving zero weights.
    std::vector<std::string> missing_required;
    auto require_tensor = [&](const std::string &name, float *dst, size_t rows, size_t cols, bool should_transpose,
                              bool allow_prefix = false) {
        // Packed-only mode: the FP32 tensor was intentionally not loaded for
        // quantized 2D weights — the packed QuantWeight covers them.
        if (packed_only && name != "token_embd.weight" && name != "output.weight") {
            auto qit = qmap.find(name);
            if (qit != qmap.end() && io::quant_weight_dequantizable(qit->second)) {
                return;
            }
        }
        if (!copy_tensor(name, dst, rows, cols, should_transpose, allow_prefix)) {
            missing_required.push_back(name);
        }
    };

    // Try several tensor-name candidates per slot; succeed on the first match.
    // Packed-only quantized 2D weights are satisfied via qmap (dequantizable).
    auto require_tensor_any = [&](const std::vector<std::string> &names, float *dst, size_t rows, size_t cols,
                                  bool transpose, bool allow_prefix = false) -> bool {
        for (const auto &n : names) {
            bool ok = copy_tensor(n, dst, rows, cols, transpose, allow_prefix);
            if (!ok && packed_only && n != "token_embd.weight" && n != "output.weight") {
                auto qit = qmap.find(n);
                if (qit != qmap.end() && io::quant_weight_dequantizable(qit->second)) {
                    ok = true;
                }
            }
            if (ok) {
                return true;
            }
        }
        missing_required.push_back(names.front());
        return false;
    };

    // Embedding (no transpose: rows=vocab_size, cols=hidden)
    if (model->embed_tokens() != nullptr) {
        require_tensor("token_embd.weight", model->embed_tokens()->data.data(), vocab_size, hidden, false, true);
    }

    // Only the "llama" arch family stores Q/K with RoPE head_dim pairs
    // permuted in GGUF (verified against Qwen2 GGUFs, which are stored in
    // plain HF order). Other archs must NOT be unpermuted.
    const bool rope_perm = (io::gguf_architecture(gguf_path) == "llama") && [] {
#if defined(_MSC_VER)
        char buf[8];
        size_t len = 0;
        return !(getenv_s(&len, buf, sizeof(buf), "SERIUS_GGUF_ROPE_PERM") == 0 && len > 0 && buf[0] == '0');
#else
        const char *e = std::getenv("SERIUS_GGUF_ROPE_PERM");
        return e == nullptr || e[0] != '0';
#endif
    }();

    // Layers — local index li maps to global transformer layer pp_start+li.
    const bool is_gemma = cfg.architecture == model::ModelArchitecture::kGemma;
    const bool is_gemma2 = cfg.architecture == model::ModelArchitecture::kGemma2;
    const bool is_phi = cfg.architecture == model::ModelArchitecture::kPhi;
    const bool is_moe = cfg.architecture == model::ModelArchitecture::kMoE;
    // Gemma and Phi GGUFs store Q/K in plain HF order — no RoPE head-pair permutation.
    const bool do_rope_perm = rope_perm && !is_gemma && !is_gemma2 && !is_phi;
    for (size_t li = 0; li < model->layers().size(); ++li) {
        const size_t l = pp_start + li;
        if (l >= num_layers) break;
        model::LLaMABlock *block = model->layers()[li].get();
        std::string pfx = "blk." + std::to_string(l) + ".";

        if (is_gemma2) {
            require_tensor_any({pfx + "attn_norm.weight", pfx + "attention_norm.weight"},
                               block->input_layernorm_weight->data.data(), 1, hidden, false);
            require_tensor(pfx + "attn_q.weight", block->q_proj->data.data(), q_dim, hidden, true);
            require_tensor(pfx + "attn_k.weight", block->k_proj->data.data(), kv_dim, hidden, true);
            require_tensor(pfx + "attn_v.weight", block->v_proj->data.data(), kv_dim, hidden, true);
            copy_tensor(pfx + "attn_q.bias", block->q_bias->data.data(), 1, q_dim, false);
            copy_tensor(pfx + "attn_k.bias", block->k_bias->data.data(), 1, kv_dim, false);
            copy_tensor(pfx + "attn_v.bias", block->v_bias->data.data(), 1, kv_dim, false);
            require_tensor_any({pfx + "attn_output.weight", pfx + "attention.output.weight"},
                               block->o_proj->data.data(), hidden, q_dim, true);
            require_tensor_any({pfx + "attn_post_norm.weight", pfx + "post_attention_norm.weight",
                                pfx + "post_attention_layernorm.weight"},
                               block->post_attention_layernorm_weight->data.data(), 1, hidden, false);
            require_tensor_any({pfx + "ffn_norm.weight", pfx + "pre_feedforward_layernorm.weight"},
                               block->pre_feedforward_layernorm_weight->data.data(), 1, hidden, false);
            require_tensor_any({pfx + "ffn_post_norm.weight", pfx + "post_ffw_norm.weight",
                                pfx + "post_feedforward_layernorm.weight"},
                               block->post_feedforward_layernorm_weight->data.data(), 1, hidden, false);
            require_tensor(pfx + "ffn_gate.weight", block->gate_proj->data.data(), inter_size, hidden, true);
            require_tensor(pfx + "ffn_up.weight", block->up_proj->data.data(), inter_size, hidden, true);
            require_tensor(pfx + "ffn_down.weight", block->down_proj->data.data(), hidden, inter_size, true);
        } else if (is_phi) {
            require_tensor_any({pfx + "attn_norm.weight"}, block->input_layernorm_weight->data.data(), 1, hidden,
                               false);
            const std::vector<std::string> qkv_names = {pfx + "attn_qkv.weight"};
            const bool qkv_dense = split_fused_tensor(
                qkv_names,
                {block->q_proj->data.data(), block->k_proj->data.data(), block->v_proj->data.data()},
                {q_dim, kv_dim, kv_dim}, hidden);
            const auto qkv_packed = qmap.find(qkv_names.front());
            const bool qkv_packed_valid =
                qkv_packed != qmap.end() && qkv_packed->second.in == hidden &&
                qkv_packed->second.out == q_dim + 2 * kv_dim && io::quant_weight_dequantizable(qkv_packed->second);
            if (!qkv_dense && !qkv_packed_valid) {
                missing_required.push_back(qkv_names.front());
            }
            copy_tensor(pfx + "attn_q.bias", block->q_bias->data.data(), 1, q_dim, false);
            copy_tensor(pfx + "attn_k.bias", block->k_bias->data.data(), 1, kv_dim, false);
            copy_tensor(pfx + "attn_v.bias", block->v_bias->data.data(), 1, kv_dim, false);
            require_tensor(pfx + "attn_output.weight", block->o_proj->data.data(), hidden, q_dim, true);
            require_tensor(pfx + "ffn_norm.weight", block->post_attention_layernorm_weight->data.data(), 1, hidden,
                           false);
            const std::vector<std::string> gate_up_names = {pfx + "ffn_up.weight"};
            const bool gate_up_dense = split_fused_tensor(
                gate_up_names, {block->gate_proj->data.data(), block->up_proj->data.data()},
                {inter_size, inter_size}, hidden);
            const auto gate_up_packed = qmap.find(gate_up_names.front());
            const bool gate_up_packed_valid =
                gate_up_packed != qmap.end() && gate_up_packed->second.in == hidden &&
                gate_up_packed->second.out == 2 * inter_size &&
                io::quant_weight_dequantizable(gate_up_packed->second);
            if (!gate_up_dense && !gate_up_packed_valid) {
                missing_required.push_back(gate_up_names.front());
            }
            require_tensor(pfx + "ffn_down.weight", block->down_proj->data.data(), hidden, inter_size, true);
        } else if (is_gemma) {
            // Gemma tensor-name candidates: llama.cpp GGUF convention first,
            // then the `attention.*`/`post_attention_norm.*` variants.
            require_tensor_any({pfx + "attn_norm.weight", pfx + "attention_norm.weight"},
                               block->input_layernorm_weight->data.data(), 1, hidden, false);
            require_tensor_any({pfx + "attn_q.weight", pfx + "attention.q_weight"},
                               block->q_proj->data.data(), q_dim, hidden, true);
            require_tensor_any({pfx + "attn_k.weight", pfx + "attention.k_weight"},
                               block->k_proj->data.data(), kv_dim, hidden, true);
            require_tensor_any({pfx + "attn_v.weight", pfx + "attention.v_weight"},
                               block->v_proj->data.data(), kv_dim, hidden, true);
            copy_tensor(pfx + "attn_q.bias", block->q_bias->data.data(), 1, q_dim, false);
            copy_tensor(pfx + "attn_k.bias", block->k_bias->data.data(), 1, kv_dim, false);
            copy_tensor(pfx + "attn_v.bias", block->v_bias->data.data(), 1, kv_dim, false);
            require_tensor_any({pfx + "attn_output.weight", pfx + "attention.output.weight"},
                               block->o_proj->data.data(), hidden, q_dim, true);
            require_tensor_any({pfx + "ffn_norm.weight", pfx + "post_attention_norm.weight",
                                pfx + "post_attention_layernorm.weight"},
                               block->post_attention_layernorm_weight->data.data(), 1, hidden, false);
            // Gemma MLP is non-gated: up_proj + down_proj only; gate_proj stays zero.
            require_tensor_any({pfx + "ffn_up.weight"}, block->up_proj->data.data(), inter_size, hidden, true);
            require_tensor_any({pfx + "ffn_down.weight"}, block->down_proj->data.data(), hidden, inter_size, true);
        } else {
            require_tensor(pfx + "attn_norm.weight", block->input_layernorm_weight->data.data(), 1, hidden, false);
            require_tensor(pfx + "attn_q.weight", block->q_proj->data.data(), q_dim, hidden, true);
            require_tensor(pfx + "attn_k.weight", block->k_proj->data.data(), kv_dim, hidden, true);
            // GGUF permutes Q/K head_dim pairs for RoPE (llama arch only); restore HF ordering.
            // Packed-only loads keep the FP32 buffers empty — the permutation is
            // applied to the packed rows in take_quant() instead.
            if (do_rope_perm && block->q_proj->data.size() > 0) {
                unpermute_gguf_rope_heads(block->q_proj->data.data(), hidden, q_dim, head_dim);
                unpermute_gguf_rope_heads(block->k_proj->data.data(), hidden, kv_dim, head_dim);
            }
            require_tensor(pfx + "attn_v.weight", block->v_proj->data.data(), kv_dim, hidden, true);
            copy_tensor(pfx + "attn_q.bias", block->q_bias->data.data(), 1, q_dim, false);
            copy_tensor(pfx + "attn_k.bias", block->k_bias->data.data(), 1, kv_dim, false);
            copy_tensor(pfx + "attn_v.bias", block->v_bias->data.data(), 1, kv_dim, false);
            require_tensor(pfx + "attn_output.weight", block->o_proj->data.data(), hidden, q_dim, true);
            require_tensor(pfx + "ffn_norm.weight", block->post_attention_layernorm_weight->data.data(), 1, hidden, false);
            if (!is_moe) {
                require_tensor(pfx + "ffn_gate.weight", block->gate_proj->data.data(), inter_size, hidden, true);
                require_tensor(pfx + "ffn_up.weight", block->up_proj->data.data(), inter_size, hidden, true);
                require_tensor(pfx + "ffn_down.weight", block->down_proj->data.data(), hidden, inter_size, true);
            } else {
                auto copy_moe_required = [&](const std::string &name, core::Tensor &dst) {
                    auto it = tensors.find(pfx + name);
                    if (it == tensors.end()) {
                        if (qmap.find(pfx + name) == qmap.end()) {
                            missing_required.push_back(pfx + name);
                        }
                        return;
                    }
                    dst = it->second;
                };
                copy_moe_required("ffn_gate_inp.weight", block->moe_router_dense);
                copy_moe_required("ffn_gate_exps.weight", block->moe_gate_exps_dense);
                copy_moe_required("ffn_up_exps.weight", block->moe_up_exps_dense);
                copy_moe_required("ffn_down_exps.weight", block->moe_down_exps_dense);
                if (has_moe_shared_expert) {
                    copy_moe_required("ffn_gate_inp_shexp.weight", block->moe_shared_gate);
                    copy_moe_required("ffn_gate_shexp.weight", block->gate_proj->data);
                    copy_moe_required("ffn_up_shexp.weight", block->up_proj->data);
                    copy_moe_required("ffn_down_shexp.weight", block->down_proj->data);
                }
            }
        }
    }

    memprof("post-layer-copies");

    // Final norm and lm_head
    if (model->norm_weight() != nullptr) {
        require_tensor("output_norm.weight", model->norm_weight()->data.data(), 1, hidden, false);
    }
    if (model->lm_head() != nullptr) {
        const bool lm_head_ok =
            copy_tensor("output.weight", model->lm_head()->data.data(), vocab_size, hidden, true, true) ||
            copy_tensor("token_embd.weight", model->lm_head()->data.data(), vocab_size, hidden, true, true);
        if (!lm_head_ok) {
            missing_required.emplace_back("output.weight/token_embd.weight");
        }
        build_lm_head_t(model);
        memprof("post-lm-head-t");
    }

    if (!missing_required.empty()) {
        std::cerr << "[Loader] GGUF: refusing to load " << gguf_path << " — " << missing_required.size()
                  << " required tensor(s) missing or unreadable";
        const size_t show = std::min<size_t>(missing_required.size(), 8);
        for (size_t i = 0; i < show; ++i) {
            std::cerr << (i == 0 ? ": " : ", ") << missing_required[i];
        }
        if (missing_required.size() > show) {
            std::cerr << ", ... (" << (missing_required.size() - show) << " more)";
        }
        std::cerr << "\n";
        return false;
    }

    // Populate packed-quantized weights for the fast M==1 decode path.
    // GGUF stores Q/K rows with RoPE pairs interleaved; reorder rows to HF
    // layout (same permutation as unpermute_gguf_rope_heads on the FP32 path).
    auto take_quant = [&](const std::string &name, bool rope_perm, size_t exp_in,
                          size_t exp_out) -> quant::QuantWeight {
        auto it = qmap.find(name);
        if (it == qmap.end()) {
            return {};
        }
        if (it->second.in != exp_in || it->second.out != exp_out) {
            return {};
        }
        // Move the packed bytes out of qmap: each QuantWeight is taken exactly
        // once, and copying would double the ~0.5-1 B/param host footprint
        // for the whole load (qmap + block members coexisting).
        quant::QuantWeight w = std::move(it->second);
        if (rope_perm && head_dim >= 2 && (head_dim % 2) == 0 && w.out % head_dim == 0) {
            const size_t half = head_dim / 2;
            const size_t nh = w.out / head_dim;
            const size_t rb = w.row_bytes();
            // row_bytes() truncates for K-quants when `in` isn't a multiple of
            // the superblock size, and a malformed tensor could carry fewer
            // bytes than out*rb — both would make the memcpy below run out of
            // bounds. Skip the permutation unless the buffer fully covers it.
            if (rb == 0 || w.bytes.size() < w.out * rb) {
                return w;
            }
            quant::QuantBytes perm(w.bytes.size());
            for (size_t h = 0; h < nh; ++h) {
                for (size_t s = 0; s < head_dim; ++s) {
                    // HF row s <- GGUF row: first half even slots, second half odd.
                    const size_t src_local = (s < half) ? (2 * s) : (2 * (s - half) + 1);
                    const size_t dst = (h * head_dim + s) * rb;
                    const size_t src = (h * head_dim + src_local) * rb;
                    std::memcpy(perm.data() + dst, w.bytes.data() + src, rb);
                }
            }
            w.bytes = std::move(perm);
        }
        return w;
    };
    auto take_expert_quant = [&](const std::string &name, size_t exp_in, size_t exp_out,
                                 size_t experts) -> std::vector<quant::QuantWeight> {
        auto it = qmap.find(name);
        if (it == qmap.end() || it->second.in != exp_in || it->second.out != exp_out * experts) {
            return {};
        }
        quant::QuantWeight packed = std::move(it->second);
        const size_t row_bytes = packed.row_bytes();
        const size_t bytes_per_expert = row_bytes * exp_out;
        if (row_bytes == 0 || packed.bytes.size() != bytes_per_expert * experts) {
            return {};
        }
        std::vector<quant::QuantWeight> result(experts);
        for (size_t expert = 0; expert < experts; ++expert) {
            auto &weight = result[expert];
            weight.type = packed.type;
            weight.in = exp_in;
            weight.out = exp_out;
            const size_t begin = expert * bytes_per_expert;
            weight.bytes.assign(packed.bytes.begin() + begin, packed.bytes.begin() + begin + bytes_per_expert);
        }
        return result;
    };

    for (size_t li = 0; li < model->layers().size(); ++li) {
        const size_t l = pp_start + li;
        if (l >= num_layers) break;
        model::LLaMABlock *block = model->layers()[li].get();
        const std::string p = "blk." + std::to_string(l) + ".";
        if (is_phi) {
            block->qkv_w = take_quant(p + "attn_qkv.weight", false, hidden, q_dim + 2 * kv_dim);
            block->gate_up_w = take_quant(p + "ffn_up.weight", false, hidden, 2 * inter_size);
        } else {
            block->q_w = take_quant(p + "attn_q.weight", rope_perm, hidden, q_dim);
            block->k_w = take_quant(p + "attn_k.weight", rope_perm, hidden, kv_dim);
            block->v_w = take_quant(p + "attn_v.weight", false, hidden, kv_dim);
        }
        block->o_w = take_quant(p + "attn_output.weight", false, q_dim, hidden);
        const std::string gate_name = has_moe_shared_expert ? "ffn_gate_shexp.weight" : "ffn_gate.weight";
        const std::string up_name = has_moe_shared_expert ? "ffn_up_shexp.weight" : "ffn_up.weight";
        const std::string down_name = has_moe_shared_expert ? "ffn_down_shexp.weight" : "ffn_down.weight";
        if (!is_phi) {
            block->gate_w = take_quant(p + gate_name, false, hidden, shared_inter_size);
            block->up_w = take_quant(p + up_name, false, hidden, shared_inter_size);
        }
        block->down_w = take_quant(p + down_name, false, shared_inter_size, hidden);
        block->moe_router_w = take_quant(p + "ffn_gate_inp.weight", false, hidden, cfg.num_experts);
        if (!block->moe_router_w.valid()) {
            auto router = tensors.find(p + "ffn_gate_inp.weight");
            if (router != tensors.end()) {
                block->moe_router_dense = router->second;
            }
        }
        if (is_moe) {
            block->moe_gate_exps_w =
                take_expert_quant(p + "ffn_gate_exps.weight", hidden, inter_size, cfg.num_experts);
            block->moe_up_exps_w =
                take_expert_quant(p + "ffn_up_exps.weight", hidden, inter_size, cfg.num_experts);
            block->moe_down_exps_w =
                take_expert_quant(p + "ffn_down_exps.weight", inter_size, hidden, cfg.num_experts);
            auto packed_experts_valid = [&](const std::vector<quant::QuantWeight> &weights, size_t in,
                                            size_t out) {
                return weights.size() == cfg.num_experts &&
                       std::all_of(weights.begin(), weights.end(), [&](const quant::QuantWeight &weight) {
                           return weight.valid() && weight.in == in && weight.out == out;
                       });
            };
            if ((!block->moe_router_w.valid() && block->moe_router_dense.size() == 0) ||
                (block->moe_gate_exps_dense.size() == 0 &&
                 !packed_experts_valid(block->moe_gate_exps_w, hidden, inter_size)) ||
                (block->moe_up_exps_dense.size() == 0 &&
                 !packed_experts_valid(block->moe_up_exps_w, hidden, inter_size)) ||
                (block->moe_down_exps_dense.size() == 0 &&
                 !packed_experts_valid(block->moe_down_exps_w, inter_size, hidden)) ||
                (has_moe_shared_expert &&
                 (block->moe_shared_gate.size() != hidden ||
                  ((block->gate_proj->data.size() == 0 || block->up_proj->data.size() == 0 ||
                    block->down_proj->data.size() == 0) &&
                   (!block->gate_w.valid() || !block->up_w.valid() || !block->down_w.valid()))))) {
                std::cerr << "[Loader] GGUF: missing or invalid MoE router/expert tensors at " << p << "\n";
                return false;
            }
        }
        auto copy_moe_tensor = [&](const char *suffix, core::Tensor &dst) {
            auto it = tensors.find(p + suffix);
            if (it != tensors.end()) {
                dst = it->second;
            }
        };
        copy_moe_tensor("ffn_gate_exps.weight", block->moe_gate_exps_dense);
        copy_moe_tensor("ffn_up_exps.weight", block->moe_up_exps_dense);
        copy_moe_tensor("ffn_down_exps.weight", block->moe_down_exps_dense);

        // SERIUS_REQUANT=q41|q40: requantize Q8_0 layer weights to a lower
        // bitwidth at load. Decode is DRAM-bound (~8.4 GB/s streaming), so
        // ~33-47% fewer weight bytes buys proportional tok/s at a quality
        // cost. Applied before fusion so qkv_w/gate_up_w stay uniform-type.
        static const int requant_mode = [] {
            const char *e = nullptr;
#if defined(_MSC_VER)
            static char buf[8];
            size_t len = 0;
            if (getenv_s(&len, buf, sizeof(buf), "SERIUS_REQUANT") == 0) {
                e = buf;
            }
#else
            e = std::getenv("SERIUS_REQUANT");
#endif
            if (e == nullptr) {
                return 0;
            }
            if (std::strcmp(e, "q41") == 0) {
                return 41;
            }
            if (std::strcmp(e, "q40") == 0) {
                return 40;
            }
            return 0;
        }();
        if (requant_mode != 0) {
            auto requant_q8 = [&](quant::QuantWeight &w) {
                if (w.type != quant::QuantType::Q8_0 || !io::quant_weight_dequantizable(w)) {
                    return;
                }
                quant::QuantWeight r = (requant_mode == 41) ? io::quant_weight_q80_to_q41(w)
                                                            : io::quant_weight_q80_to_q40(w);
                if (r.valid()) {
                    w = std::move(r);
                }
            };
            requant_q8(block->q_w);
            requant_q8(block->k_w);
            requant_q8(block->v_w);
            requant_q8(block->o_w);
            requant_q8(block->gate_w);
            requant_q8(block->up_w);
            requant_q8(block->down_w);
        }

        // Fuse row-compatible quantized weights into single GEMV calls.
        auto fuse_rows = [](const quant::QuantWeight &a, const quant::QuantWeight &b,
                            const quant::QuantWeight &c) -> quant::QuantWeight {
            if (!a.valid() || !b.valid() || !c.valid()) {
                return {};
            }
            if (a.type != b.type || a.type != c.type || a.in != b.in || a.in != c.in ||
                a.row_bytes() != b.row_bytes() || a.row_bytes() != c.row_bytes()) {
                return {};
            }
            quant::QuantWeight f;
            f.type = a.type;
            f.in = a.in;
            f.out = a.out + b.out + c.out;
            f.bytes.reserve(a.bytes.size() + b.bytes.size() + c.bytes.size());
            f.bytes.insert(f.bytes.end(), a.bytes.begin(), a.bytes.end());
            f.bytes.insert(f.bytes.end(), b.bytes.begin(), b.bytes.end());
            f.bytes.insert(f.bytes.end(), c.bytes.begin(), c.bytes.end());
            return f;
        };
        auto fuse_rows2 = [](const quant::QuantWeight &a, const quant::QuantWeight &b) -> quant::QuantWeight {
            if (!a.valid() || !b.valid()) {
                return {};
            }
            if (a.type != b.type || a.in != b.in || a.row_bytes() != b.row_bytes()) {
                return {};
            }
            quant::QuantWeight f;
            f.type = a.type;
            f.in = a.in;
            f.out = a.out + b.out;
            f.bytes.reserve(a.bytes.size() + b.bytes.size());
            f.bytes.insert(f.bytes.end(), a.bytes.begin(), a.bytes.end());
            f.bytes.insert(f.bytes.end(), b.bytes.begin(), b.bytes.end());
            return f;
        };
        if (!block->qkv_w.valid()) {
            block->qkv_w = fuse_rows(block->q_w, block->k_w, block->v_w);
        }
        if (!block->gate_up_w.valid()) {
            block->gate_up_w = fuse_rows2(block->gate_w, block->up_w);
        }
        if (l == 0) {
            std::cerr << "[Loader] quant: q=" << static_cast<int>(block->q_w.type)
                      << " k=" << static_cast<int>(block->k_w.type) << " v=" << static_cast<int>(block->v_w.type)
                      << " o=" << static_cast<int>(block->o_w.type) << " gate=" << static_cast<int>(block->gate_w.type)
                      << " up=" << static_cast<int>(block->up_w.type)
                      << " down=" << static_cast<int>(block->down_w.type) << "\n";
        }
        // Mixed-type fusion fallback: Q4_K q/k can't fuse with a Q4_1 v
        // (Q6_K-derived). Expand Q4_K members to Q4_1 and retry — the fused
        // GEMV needs one kind per launch.
        if (!block->qkv_w.valid() && !is_gemma2) {
            auto as_q41 = [](const quant::QuantWeight &w) -> quant::QuantWeight {
                if (w.type == quant::QuantType::Q4_K) {
                    return io::quant_weight_q4k_to_q41(w);
                }
                if (w.type == quant::QuantType::Q8_0) {
                    return io::quant_weight_q80_to_q41(w);
                }
                return w;
            };
            block->qkv_w = fuse_rows(as_q41(block->q_w), as_q41(block->k_w), as_q41(block->v_w));
        }
        if (!block->gate_up_w.valid()) {
            auto as_q41 = [](const quant::QuantWeight &w) -> quant::QuantWeight {
                if (w.type == quant::QuantType::Q4_K) {
                    return io::quant_weight_q4k_to_q41(w);
                }
                if (w.type == quant::QuantType::Q8_0) {
                    return io::quant_weight_q80_to_q41(w);
                }
                return w;
            };
            block->gate_up_w = fuse_rows2(as_q41(block->gate_w), as_q41(block->up_w));
        }
        if (l == 0) {
            std::cerr << "[Loader] fused: qkv=" << block->qkv_w.valid() << " gate_up=" << block->gate_up_w.valid()
                      << " o=" << block->o_w.valid() << " down=" << block->down_w.valid() << "\n";
        }
        // The fused weights cover q/k/v and gate/up on every decode and
        // prefill path; once fusion succeeded with the expected shapes the
        // unfused packed copies are dead weight (~1 B/param each — several
        // GB on 7B+ models). Shapes are checked because the per-projection
        // fallback in llama_inference still reads the unfused weights when
        // a fused weight is missing or mis-shaped.
        const bool qkv_fused = block->qkv_w.valid() && block->qkv_w.in == hidden &&
            block->qkv_w.out == q_dim + 2 * kv_dim;
        const bool gu_fused = block->gate_up_w.valid() && block->gate_up_w.in == hidden &&
            block->gate_up_w.out == 2 * inter_size;
        if (qkv_fused) {
            quant::QuantBytes().swap(block->q_w.bytes);
            quant::QuantBytes().swap(block->k_w.bytes);
            quant::QuantBytes().swap(block->v_w.bytes);
        }
        if (gu_fused) {
            quant::QuantBytes().swap(block->gate_w.bytes);
            quant::QuantBytes().swap(block->up_w.bytes);
        }
    }
    memprof("post-quant-fusion");
    if (model->lm_head() != nullptr) {
        quant::QuantWeight lq = take_quant("output.weight", false, hidden, vocab_size);
        if (!lq.valid()) {
            lq = take_quant("token_embd.weight", false, hidden, vocab_size);
        }
        // A Q8_0/Q6_K-derived token_embd reused as lm_head costs ~2x the
        // per-token DRAM traffic of Q4_0; requantize from the already-
        // dequantized FP32 head. Also fires when no packed weight exists at
        // all (e.g. Q6_K embd, which we dequantize but don't pack).
        if ((!lq.valid() || lq.type != quant::QuantType::Q4_0) && model->lm_head_t().size() == vocab_size * hidden) {
            lq = quantize_fp32_to_q40(model->lm_head_t().data(), vocab_size, hidden);
        }
        if (lq.valid()) {
            model->lm_head_q() = std::move(lq);
            // lm_head_t's remaining consumers are covered: seq_len==1
            // logits use the packed head, seq_len>1 falls back to the
            // lm_head param matmul, and logit_lens_head rebuilds the
            // transpose on demand. Drop the vocab×hidden FP32 copy
            // (~2 GB on 7B+ models).
            model->lm_head_t() = core::Tensor();
        }
    }

    memprof("pre-packed-only-release");
    // SERIUS_GGUF_PACKED_ONLY=1: drop the dense FP32 copies of the big
    // projection weights once their packed QuantWeight exists. Decode uses
    // matvec_q; the batched/prefill path dequantizes on the fly. Embeddings,
    // norms, biases and lm_head stay dense (needed every token). Cuts host
    // RAM from ~4 B/param to roughly the packed size -- required for models
    // that don't fit otherwise (e.g. 7B on 24 GB).
    if (packed_only) {
        size_t released = 0;
        for (auto &blk_ptr : model->layers()) {
            model::LLaMABlock *block = blk_ptr.get();
            auto release_if_quant = [&](core::autograd::Node *param, const quant::QuantWeight &qw) {
                if (param != nullptr && qw.valid() && io::quant_weight_dequantizable(qw) &&
                    param->data.size() > 0) {
                    param->data = core::Tensor();
                    ++released;
                }
            };
            // Unfused q/k/v and gate/up bytes were released after fusion —
            // the fused weight is the effective packed copy for those
            // projections (it is only absent when fusion failed, in which
            // case the unfused bytes were kept).
            auto eff_w = [](const quant::QuantWeight &fused, const quant::QuantWeight &unfused)
                -> const quant::QuantWeight & { return fused.valid() ? fused : unfused; };
            release_if_quant(block->q_proj.get(), eff_w(block->qkv_w, block->q_w));
            release_if_quant(block->k_proj.get(), eff_w(block->qkv_w, block->k_w));
            release_if_quant(block->v_proj.get(), eff_w(block->qkv_w, block->v_w));
            release_if_quant(block->o_proj.get(), block->o_w);
            release_if_quant(block->gate_proj.get(), eff_w(block->gate_up_w, block->gate_w));
            release_if_quant(block->up_proj.get(), eff_w(block->gate_up_w, block->up_w));
            release_if_quant(block->down_proj.get(), block->down_w);
        }
        std::cerr << "[Loader] packed-only: released " << released
                  << " dense FP32 projection tensors (GGUF weights stay packed)\n";
        // Safety net: every projection whose FP32 copy was skipped or
        // released must have a usable packed QuantWeight — otherwise the
        // model would silently run on missing weights.
        for (auto &blk_ptr : model->layers()) {
            model::LLaMABlock *block = blk_ptr.get();
            // A projection counts as covered when its param has dense data
            // OR a usable packed weight exists — fused for q/k/v and
            // gate/up (the unfused bytes may have been released), unfused
            // for o/down.
            const bool qkv_cov = block->qkv_w.valid() ||
                (block->q_w.valid() && block->k_w.valid() && block->v_w.valid());
            // Gemma MLP is non-gated: gate_proj/gate_w are unused; coverage
            // rests on up_proj (+ fused gate_up_w, which is invalid for Gemma).
            const bool routed_moe_cov =
                (block->moe_gate_exps_dense.size() > 0 && block->moe_up_exps_dense.size() > 0 &&
                 block->moe_down_exps_dense.size() > 0) ||
                (!block->moe_gate_exps_w.empty() && !block->moe_up_exps_w.empty() &&
                 !block->moe_down_exps_w.empty());
            const bool shared_moe_cov =
                !has_moe_shared_expert ||
                (block->moe_shared_gate.size() == hidden &&
                 (block->gate_up_w.valid() ||
                  (block->gate_w.valid() && block->up_w.valid()) ||
                  (block->gate_proj->data.size() > 0 && block->up_proj->data.size() > 0)) &&
                 (block->down_w.valid() || block->down_proj->data.size() > 0));
            const bool moe_cov = routed_moe_cov && shared_moe_cov;
            const bool gu_cov = is_gemma
                ? (block->gate_up_w.valid() || block->up_w.valid())
                : is_moe
                    ? moe_cov
                    : (block->gate_up_w.valid() || (block->gate_w.valid() && block->up_w.valid()));
            // Gemma MLP is non-gated: gate_proj is unused and intentionally empty.
            const bool gate_required = !is_gemma && !is_moe;
            auto missing_weight = [&](core::autograd::Node *param, bool covered) {
                return param != nullptr && param->data.size() == 0 && !covered;
            };
            if (missing_weight(block->q_proj.get(), qkv_cov) ||
                missing_weight(block->k_proj.get(), qkv_cov) ||
                missing_weight(block->v_proj.get(), qkv_cov) ||
                missing_weight(block->o_proj.get(), block->o_w.valid()) ||
                (gate_required && missing_weight(block->gate_proj.get(), gu_cov)) ||
                missing_weight(block->up_proj.get(), gu_cov) ||
                missing_weight(block->down_proj.get(), is_moe ? moe_cov : block->down_w.valid())) {
                std::cerr << "[Loader] packed-only: a projection has neither FP32 nor packed weights - "
                             "refusing to load "
                          << gguf_path << "\n";
                return false;
            }
        }
    }
    memprof("post-packed-release");

    std::cout << "[Loader] GGUF: loaded " << tensors.size() << " dequantised tensors from " << gguf_path << "\n";
    return true;
}

bool load_llama_weights_from_dir(const std::string &dir_path, model::LLaMAModel *model)
{
    if (model == nullptr) {
        return false;
    }
    bool any_file_loaded = false;
    size_t files_attempted = 0;
    size_t files_loaded = 0;
    size_t tensors_copied = 0;
    size_t tensors_expected = 0;

    try {
        // --- Priority 1: load a single GGUF file (quantised, faster) ---
        for (const auto &entry : fs::directory_iterator(dir_path)) {
            if (!entry.is_regular_file()) {
                continue;
            }
            std::string path_str = entry.path().string();
            if (path_str.size() < 5 || path_str.compare(path_str.size() - 5, 5, ".gguf") != 0) {
                continue;
            }

            files_attempted++;
            std::cout << "[Loader] Attempting to load GGUF: " << path_str << "\n";
            if (load_llama_weights_from_gguf_file(path_str, model)) {
                any_file_loaded = true;
                files_loaded++;
                std::cout << "[Loader] Successfully loaded GGUF: " << path_str << "\n";
            } else {
                std::cerr << "[Loader] Failed to load GGUF file: " << path_str << "\n";
            }
        }

        // --- Priority 2: fallback to safetensors shards ---
        if (!any_file_loaded) {
            if (model_params_deferred(model)) {
                std::cerr << "[Loader] Deferred packed-only params cannot be filled from safetensors\n";
                return false;
            }
            for (const auto &entry : fs::directory_iterator(dir_path)) {
                if (!entry.is_regular_file()) {
                    continue;
                }
                std::string path_str = entry.path().string();
                if (path_str.size() < 12 || path_str.compare(path_str.size() - 12, 12, ".safetensors") != 0) {
                    continue;
                }

                files_attempted++;
                std::cout << "[Loader] Attempting to load: " << path_str << "\n";

                SafetensorsFile safetensors_file;
                if (load_safetensors(path_str, &safetensors_file)) {
                    size_t c = 0, e = 0;
                    load_one_file_into_model(safetensors_file, model, &c, &e);
                    if (c > 0) {
                        any_file_loaded = true;
                        files_loaded++;
                        tensors_copied += c;
                        tensors_expected += e;
                        std::cout << "[Loader] Successfully loaded: " << path_str << " (" << c << "/" << e
                                  << " tensors)\n";
                    } else {
                        std::cerr << "[Loader] No matching tensors in: " << path_str << "\n";
                    }
                } else {
                    std::cerr << "[Loader] Failed to load safetensors file: " << path_str << "\n";
                }
            }
        }
    }
    catch (const std::exception &e) {
        std::cerr << "[Loader] Error loading weights from directory: " << e.what() << "\n";
        return false;
    }

    std::cout << "[Loader] Weight loading summary: " << files_loaded << "/" << files_attempted << " files loaded\n";
    if (!any_file_loaded) {
        return false;
    }
    // Sharded models legitimately split tensors across files, so coverage is
    // checked in aggregate: missing mandatory tensors mean the directory does
    // not contain a complete model for this config.
    if (tensors_expected > 0 && tensors_copied * 10 < tensors_expected * 9) {
        std::cerr << "[Loader] Incomplete weights: " << tensors_copied << "/" << tensors_expected
                  << " expected tensors found - refusing to publish a partial model\n";
        return false;
    }
    return true;
}

}  // namespace io
}  // namespace serius
