#define SERIUS_C_BUILDING 1

#include "serius/serius.h"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <memory>
#include <mutex>
#include <nlohmann/json.hpp>
#include <random>
#include <string>
#include <vector>

#include "../cli/llama_loader.h"
#include "../common/defaults.h"
#include "../infer/json_grammar.h"
#include "../infer/llama_inference.h"
#include "../infer/sampler.h"
#include "../server/server_internal.h"
#include "../tokenizer/bpe.h"
#include "../transformer/llama_model.h"

#ifndef SERIUS_VERSION
#define SERIUS_VERSION "0.1.0"
#endif

struct serius_model
{
    std::unique_ptr<serius::cli::LlamaCliModel> inner;
    bool is_chatml = false;
    mutable std::mutex tok_mutex;
};

struct serius_context
{
    serius_model_t *model = nullptr;  // non-owning; caller must keep model alive
    serius::infer::KVCache kv_cache;
    std::vector<serius::TokenId> cached_token_ids;
    std::mutex mutex;
};

namespace {

thread_local std::string g_last_error;

void set_error(const std::string &msg)
{
    g_last_error = msg;
}

void clear_error()
{
    g_last_error.clear();
}

char *dup_cstr(const std::string &s)
{
    char *buf = static_cast<char *>(std::malloc(s.size() + 1));
    if (!buf) {
        set_error("out of memory");
        return nullptr;
    }
    if (!s.empty()) {
        std::memcpy(buf, s.data(), s.size());
    }
    buf[s.size()] = '\0';
    return buf;
}

int32_t copy_to_buf(const std::string &s, char *out_buf, int32_t buf_size)
{
    if (out_buf != nullptr && buf_size > 0) {
        const size_t max_copy = static_cast<size_t>(buf_size - 1);
        const size_t n = std::min(s.size(), max_copy);
        if (n > 0) {
            std::memcpy(out_buf, s.data(), n);
        }
        out_buf[n] = '\0';
    }
    return static_cast<int32_t>(s.size());
}

std::string run_generate_internal(serius_context_t *ctx, const std::string &prompt,
                                  const serius_generate_params *params_in, bool default_prepend_bos,
                                  serius_token_callback_t on_token, void *user_data)
{
    const serius_generate_params p = params_in ? *params_in : serius_generate_params_default();
    const uint32_t max_tokens = p.max_tokens > 0 ? p.max_tokens : static_cast<uint32_t>(serius::defaults::kMaxNewTokens);
    const uint64_t seed = p.seed != 0 ? p.seed : std::random_device{}();
    const bool prepend_bos = (p.prepend_bos < 0) ? default_prepend_bos : (p.prepend_bos != 0);

    std::vector<std::string> stops;
    if (p.stop_sequences != nullptr && p.num_stop_sequences > 0) {
        stops.reserve(p.num_stop_sequences);
        for (uint32_t i = 0; i < p.num_stop_sequences; ++i) {
            if (p.stop_sequences[i] != nullptr && *p.stop_sequences[i] != '\0') {
                stops.emplace_back(p.stop_sequences[i]);
            }
        }
    }

    std::unique_ptr<serius::infer::JsonSchemaDecoder> grammar;
    if (p.json_schema != nullptr && *p.json_schema != '\0') {
        auto schema_json = nlohmann::json::parse(p.json_schema);
        if (!schema_json.is_object()) {
            throw std::invalid_argument("json_schema must be a JSON object");
        }
        std::lock_guard<std::mutex> tlk(ctx->model->tok_mutex);
        grammar = serius::infer::JsonSchemaDecoder::create(schema_json, ctx->model->inner->tokenizer);
    }

    auto &tokenizer = ctx->model->inner->tokenizer;
    auto &model = *ctx->model->inner->model;

    std::vector<serius::TokenId> ids;
    {
        std::lock_guard<std::mutex> tlk(ctx->model->tok_mutex);
        ids = tokenizer.encode(prompt);
        if (prepend_bos && (ids.empty() || ids[0] != tokenizer.bos_id())) {
            ids.insert(ids.begin(), tokenizer.bos_id());
        }
    }

    std::lock_guard<std::mutex> clk(ctx->mutex);
    serius::core::Tensor logits = serius::server::prefill_llama(model, ids, ctx->kv_cache, &ctx->cached_token_ids);
    const size_t vocab_size = logits.shape().back();

    const bool penalties_on = p.frequency_penalty != 0.0f || p.presence_penalty != 0.0f;
    std::vector<float> tok_counts;
    if (penalties_on) {
        tok_counts.assign(vocab_size, 0.0f);
        for (serius::TokenId id : ids) {
            if (id >= 0 && static_cast<size_t>(id) < vocab_size) {
                tok_counts[static_cast<size_t>(id)] += 1.0f;
            }
        }
    }
    const std::vector<float> *counts_ptr = penalties_on ? &tok_counts : nullptr;

    serius::infer::Sampler sampler(p.temperature, p.top_k, p.top_p, seed);
    serius::infer::JsonSchemaDecoder *grammar_ptr = grammar.get();

    int next_id = serius::server::sample_next_token(sampler, logits, counts_ptr, p.frequency_penalty,
                                                    p.presence_penalty, grammar_ptr);

    size_t max_stop_len = 0;
    for (const auto &s : stops) {
        max_stop_len = std::max(max_stop_len, s.size());
    }

    std::string out_text;
    size_t emitted_len = 0;
    for (uint32_t gen = 0; gen < max_tokens; ++gen) {
        std::string tok_str;
        bool is_stop = false;
        {
            std::lock_guard<std::mutex> tlk(ctx->model->tok_mutex);
            tok_str = tokenizer.decode({static_cast<serius::TokenId>(next_id)});
            is_stop = serius::server::is_stop_token(tokenizer, next_id, tok_str);
        }
        if (is_stop) {
            break;
        }
        out_text += tok_str;
        if (grammar_ptr) {
            grammar_ptr->accept_text(tok_str);
        }

        if (max_stop_len > 0) {
            const size_t win = std::min(out_text.size(), tok_str.size() + max_stop_len);
            const size_t woff = out_text.size() - win;
            const size_t sp = serius::server::find_stop_seq(out_text.substr(woff), stops);
            if (sp != std::string::npos) {
                out_text.resize(woff + sp);
                if (on_token && out_text.size() > emitted_len) {
                    const std::string delta = serius::server::sanitize_utf8(out_text.substr(emitted_len));
                    if (!delta.empty()) {
                        on_token(delta.c_str(), user_data);
                    }
                    emitted_len = out_text.size();
                }
                break;
            }
            if (on_token && out_text.size() > emitted_len + max_stop_len) {
                const size_t safe_end = out_text.size() - max_stop_len;
                const std::string delta = serius::server::sanitize_utf8(out_text.substr(emitted_len, safe_end - emitted_len));
                emitted_len = safe_end;
                if (!delta.empty() && on_token(delta.c_str(), user_data) != 0) {
                    break;
                }
            }
        } else if (on_token && !tok_str.empty()) {
            const std::string delta = serius::server::sanitize_utf8(tok_str);
            emitted_len = out_text.size();
            if (!delta.empty() && on_token(delta.c_str(), user_data) != 0) {
                break;
            }
        }

        if (gen + 1 == max_tokens) {
            break;
        }

        const size_t pos = ids.size();
        ids.push_back(static_cast<serius::TokenId>(next_id));
        if (penalties_on && next_id >= 0 && static_cast<size_t>(next_id) < vocab_size) {
            tok_counts[static_cast<size_t>(next_id)] += 1.0f;
        }
        serius::core::Tensor next_logits = serius::infer::llama_forward_single_token(model, next_id, pos, &ctx->kv_cache);
        next_id = serius::server::sample_next_token(sampler, next_logits, counts_ptr, p.frequency_penalty,
                                                    p.presence_penalty, grammar_ptr);
    }

    if (on_token && out_text.size() > emitted_len) {
        const std::string tail = serius::server::sanitize_utf8(out_text.substr(emitted_len));
        if (!tail.empty()) {
            on_token(tail.c_str(), user_data);
        }
    }

    ctx->cached_token_ids = std::move(ids);
    return serius::server::sanitize_utf8(out_text);
}

}  // namespace

extern "C" {

const char *serius_version(void)
{
    return SERIUS_VERSION;
}

const char *serius_last_error(void)
{
    return g_last_error.c_str();
}

serius_model_params serius_model_params_default(void)
{
    serius_model_params p{};
    p.struct_size = static_cast<uint32_t>(sizeof(serius_model_params));
    p.gpu_mode = SERIUS_GPU_AUTO;
    p.gpu_layers = -1;
    p.quant_tag = nullptr;
    return p;
}

serius_generate_params serius_generate_params_default(void)
{
    serius_generate_params p{};
    p.struct_size = static_cast<uint32_t>(sizeof(serius_generate_params));
    p.max_tokens = static_cast<uint32_t>(serius::defaults::kMaxNewTokens);
    p.temperature = serius::defaults::kTemperature;
    p.top_k = serius::defaults::kTopK;
    p.top_p = serius::defaults::kTopP;
    p.seed = 0;
    p.frequency_penalty = 0.0f;
    p.presence_penalty = 0.0f;
    p.stop_sequences = nullptr;
    p.num_stop_sequences = 0;
    p.json_schema = nullptr;
    p.prepend_bos = -1;
    return p;
}

serius_model_t *serius_model_load(const char *path_or_hf, const serius_model_params *params)
{
    clear_error();
    if (path_or_hf == nullptr || *path_or_hf == '\0') {
        set_error("path_or_hf must not be empty");
        return nullptr;
    }

    const std::string path_str(path_or_hf);
    if (path_str.rfind("hf://", 0) != 0 && !std::filesystem::exists(path_str)) {
        set_error("model path does not exist: " + path_str);
        return nullptr;
    }

    const serius_model_params p = params ? *params : serius_model_params_default();
    const std::string gpu_str = (p.gpu_mode == SERIUS_GPU_CPU)    ? "cpu"
                                : (p.gpu_mode == SERIUS_GPU_CUDA) ? "cuda"
                                                                  : "auto";
    const std::string quant_str = p.quant_tag ? std::string(p.quant_tag) : std::string();

    try {
        auto loaded = serius::cli::load_llama_cli_model(path_str, gpu_str, quant_str, p.gpu_layers);
        if (!loaded || !loaded->model) {
            set_error("failed to load model: " + path_str);
            return nullptr;
        }
        auto handle = std::make_unique<serius_model>();
        handle->is_chatml = loaded->tokenizer.get_id("<|im_start|>") != serius::BPETokenizer::UNK_ID;
        handle->inner = std::move(loaded);
        return handle.release();
    }
    catch (const std::exception &e) {
        set_error(e.what());
        return nullptr;
    }
    catch (...) {
        set_error("unknown error loading model");
        return nullptr;
    }
}

void serius_model_free(serius_model_t *model)
{
    delete model;
}

int32_t serius_model_vocab_size(const serius_model_t *model)
{
    if (!model || !model->inner || !model->inner->model) {
        return -1;
    }
    return static_cast<int32_t>(model->inner->model->config().vocab_size);
}

size_t serius_model_context_length(const serius_model_t *model)
{
    if (!model || !model->inner || !model->inner->model) {
        return 0;
    }
    return model->inner->model->config().max_position_embeddings;
}

size_t serius_model_hidden_size(const serius_model_t *model)
{
    if (!model || !model->inner || !model->inner->model) {
        return 0;
    }
    return model->inner->model->config().hidden_size;
}

int32_t serius_model_is_chatml(const serius_model_t *model)
{
    if (!model) {
        return 0;
    }
    return model->is_chatml ? 1 : 0;
}

serius_context_t *serius_context_create(serius_model_t *model)
{
    clear_error();
    if (!model || !model->inner || !model->inner->model) {
        set_error("invalid model handle");
        return nullptr;
    }
    try {
        auto ctx = std::make_unique<serius_context>();
        ctx->model = model;
        return ctx.release();
    }
    catch (const std::exception &e) {
        set_error(e.what());
        return nullptr;
    }
}

void serius_context_free(serius_context_t *ctx)
{
    delete ctx;
}

void serius_context_reset(serius_context_t *ctx)
{
    if (!ctx) {
        return;
    }
    std::lock_guard<std::mutex> lk(ctx->mutex);
    ctx->kv_cache.clear();
    ctx->cached_token_ids.clear();
}

int32_t serius_tokenize(serius_model_t *model, const char *text, int32_t add_bos, int32_t *out_tokens,
                        int32_t max_tokens)
{
    clear_error();
    if (!model || !model->inner || !text) {
        set_error("invalid arguments to serius_tokenize");
        return -1;
    }
    try {
        std::lock_guard<std::mutex> tlk(model->tok_mutex);
        auto &tok = model->inner->tokenizer;
        std::vector<serius::TokenId> ids = tok.encode(text);
        if (add_bos != 0 && (ids.empty() || ids[0] != tok.bos_id())) {
            ids.insert(ids.begin(), tok.bos_id());
        }
        if (out_tokens != nullptr && max_tokens > 0) {
            const int32_t n = std::min(static_cast<int32_t>(ids.size()), max_tokens);
            for (int32_t i = 0; i < n; ++i) {
                out_tokens[i] = static_cast<int32_t>(ids[static_cast<size_t>(i)]);
            }
        }
        return static_cast<int32_t>(ids.size());
    }
    catch (const std::exception &e) {
        set_error(e.what());
        return -1;
    }
}

int32_t serius_detokenize(serius_model_t *model, const int32_t *tokens, int32_t num_tokens, char *out_buf,
                          int32_t buf_size)
{
    clear_error();
    if (!model || !model->inner || (num_tokens > 0 && tokens == nullptr) || num_tokens < 0) {
        set_error("invalid arguments to serius_detokenize");
        return -1;
    }
    try {
        std::vector<serius::TokenId> ids;
        ids.reserve(static_cast<size_t>(num_tokens));
        for (int32_t i = 0; i < num_tokens; ++i) {
            ids.push_back(static_cast<serius::TokenId>(tokens[i]));
        }
        std::string text;
        {
            std::lock_guard<std::mutex> tlk(model->tok_mutex);
            text = model->inner->tokenizer.decode(ids);
        }
        return copy_to_buf(text, out_buf, buf_size);
    }
    catch (const std::exception &e) {
        set_error(e.what());
        return -1;
    }
}

char *serius_generate_alloc(serius_context_t *ctx, const char *prompt, const serius_generate_params *params,
                            serius_token_callback_t on_token, void *user_data)
{
    clear_error();
    if (!ctx || !ctx->model || !ctx->model->inner || !ctx->model->inner->model || !prompt) {
        set_error("invalid arguments to serius_generate_alloc");
        return nullptr;
    }
    try {
        const std::string out = run_generate_internal(ctx, prompt, params, true, on_token, user_data);
        return dup_cstr(out);
    }
    catch (const std::exception &e) {
        set_error(e.what());
        return nullptr;
    }
    catch (...) {
        set_error("unknown generation error");
        return nullptr;
    }
}

char *serius_chat_alloc(serius_context_t *ctx, const char *messages_json, const serius_generate_params *params,
                        serius_token_callback_t on_token, void *user_data)
{
    clear_error();
    if (!ctx || !ctx->model || !ctx->model->inner || !ctx->model->inner->model || !messages_json) {
        set_error("invalid arguments to serius_chat_alloc");
        return nullptr;
    }
    try {
        nlohmann::json parsed = nlohmann::json::parse(messages_json);
        nlohmann::json wrapper;
        if (parsed.is_array()) {
            wrapper["messages"] = std::move(parsed);
        } else if (parsed.is_object() && parsed.contains("messages")) {
            wrapper = std::move(parsed);
        } else {
            set_error("messages_json must be a JSON array of {role, content} objects");
            return nullptr;
        }
        const bool is_chatml = ctx->model->is_chatml;
        const std::string prompt = serius::server::build_chat_prompt(wrapper, is_chatml);
        const std::string out = run_generate_internal(ctx, prompt, params, !is_chatml, on_token, user_data);
        return dup_cstr(out);
    }
    catch (const std::exception &e) {
        set_error(e.what());
        return nullptr;
    }
    catch (...) {
        set_error("unknown chat generation error");
        return nullptr;
    }
}

int32_t serius_generate(serius_context_t *ctx, const char *prompt, const serius_generate_params *params, char *out_buf,
                        int32_t buf_size, serius_token_callback_t on_token, void *user_data)
{
    char *s = serius_generate_alloc(ctx, prompt, params, on_token, user_data);
    if (!s) {
        return -1;
    }
    const int32_t len = copy_to_buf(s, out_buf, buf_size);
    serius_free_string(s);
    return len;
}

int32_t serius_chat(serius_context_t *ctx, const char *messages_json, const serius_generate_params *params,
                    char *out_buf, int32_t buf_size, serius_token_callback_t on_token, void *user_data)
{
    char *s = serius_chat_alloc(ctx, messages_json, params, on_token, user_data);
    if (!s) {
        return -1;
    }
    const int32_t len = copy_to_buf(s, out_buf, buf_size);
    serius_free_string(s);
    return len;
}

int32_t serius_embed(serius_model_t *model, const char *text, float *out_vec, int32_t max_dim)
{
    clear_error();
    if (!model || !model->inner || !model->inner->model || !text) {
        set_error("invalid arguments to serius_embed");
        return -1;
    }
    try {
        auto &llama = *model->inner->model;
        const size_t hs = llama.config().hidden_size;
        if (out_vec == nullptr || max_dim <= 0) {
            return static_cast<int32_t>(hs);
        }

        std::vector<serius::TokenId> ids;
        {
            std::lock_guard<std::mutex> tlk(model->tok_mutex);
            auto &tok = model->inner->tokenizer;
            ids = tok.encode(text);
            if (ids.empty()) {
                ids.push_back(tok.bos_id());
            }
        }

        std::vector<float> emb(hs, 0.0f);
        serius::core::autograd::Node *embed_node = llama.embed_tokens();
        if (embed_node && embed_node->data.size() > 0) {
            const auto &weights = embed_node->data;
            const auto &wshape = weights.shape();
            const size_t w_rows = wshape.size() >= 1 ? wshape[0] : 0;
            const size_t w_cols = wshape.size() >= 2 ? wshape[1] : 0;
            const size_t vocab = llama.config().vocab_size;
            const size_t cols = std::min(hs, w_cols);
            for (auto id : ids) {
                if (w_rows == 0 || vocab == 0) break;
                size_t tid = static_cast<size_t>(id) % vocab;
                tid %= w_rows;
                for (size_t d = 0; d < cols; ++d) {
                    emb[d] += weights.item(tid, d);
                }
            }
            const float inv = 1.0f / static_cast<float>(ids.size());
            for (size_t d = 0; d < hs; ++d) {
                emb[d] *= inv;
            }
        }

        const size_t copy_n = std::min(hs, static_cast<size_t>(max_dim));
        std::memcpy(out_vec, emb.data(), copy_n * sizeof(float));
        return static_cast<int32_t>(hs);
    }
    catch (const std::exception &e) {
        set_error(e.what());
        return -1;
    }
}

void serius_free_string(char *ptr)
{
    std::free(ptr);
}

}  // extern "C"
