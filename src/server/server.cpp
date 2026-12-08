#include "server.h"

#include <spdlog/spdlog.h>

#include <chrono>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <mutex>
#include <nlohmann/json.hpp>
#include <random>

#include "../hub/downloader.h"
#include "../infer/llama_inference.h"
#include "../infer/sampler.h"
#include "../io/config_loader.h"
#include "../io/gguf_loader.h"
#include "../io/hf_llama_loader.h"
#include "../tokenizer/bpe.h"
#include "../transformer/llama_model.h"
#include "../transformer/model.h"
#include "../transformer/qwen_model.h"
#include "gen_scheduler.h"
#include "metrics.h"
#include "server_internal.h"
#include "static_files.h"

#ifdef SERIUS_EXPERIMENTAL_RAG
#include "rag/retriever.h"
#endif

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <psapi.h>
#include <windows.h>
#pragma comment(lib, "psapi.lib")
#elif defined(__linux__)
#include <cstdlib>
#include <fstream>
#elif defined(__APPLE__)
#include <mach/mach.h>
#endif

#ifdef SERIUS_USE_CUDA
#include <cuda_runtime.h>
#endif

namespace serius {
namespace server {

namespace {

/// Resident memory of THIS server process (bytes); 0 when unsupported.
size_t process_ram_bytes()
{
#if defined(_WIN32)
    PROCESS_MEMORY_COUNTERS_EX pmc{};
    if (GetProcessMemoryInfo(GetCurrentProcess(), reinterpret_cast<PROCESS_MEMORY_COUNTERS *>(&pmc), sizeof(pmc))) {
        return static_cast<size_t>(pmc.WorkingSetSize);
    }
#elif defined(__linux__)
    std::ifstream status("/proc/self/status");
    std::string line;
    while (std::getline(status, line)) {
        if (line.rfind("VmRSS:", 0) == 0) {
            return std::strtoull(line.c_str() + 6, nullptr, 10) * 1024;
        }
    }
#elif defined(__APPLE__)
    mach_task_basic_info info;
    mach_msg_type_number_t count = MACH_TASK_BASIC_INFO_COUNT;
    if (task_info(mach_task_self(), MACH_TASK_BASIC_INFO, reinterpret_cast<task_info_t>(&info), &count) ==
        KERN_SUCCESS) {
        return static_cast<size_t>(info.resident_size);
    }
#endif
    return 0;
}

/// Device memory currently allocated in THIS process (bytes); 0 without CUDA.
size_t process_vram_bytes()
{
#ifdef SERIUS_USE_CUDA
    size_t free_bytes = 0, total_bytes = 0;
    if (cudaMemGetInfo(&free_bytes, &total_bytes) == cudaSuccess) {
        return total_bytes > free_bytes ? total_bytes - free_bytes : 0;
    }
#endif
    return 0;
}

static std::chrono::steady_clock::time_point g_start_time = std::chrono::steady_clock::now();

/// Resolve the sampling seed for a request: honor an explicit non-zero seed,
/// otherwise draw a random one so repeated requests don't replay identically.
uint64_t resolve_seed(uint64_t explicit_seed)
{
    if (explicit_seed != 0) {
        return explicit_seed;
    }
    return std::random_device{}();
}

namespace {

constexpr int kMaxChoices = 16;

uint64_t choice_seed(uint64_t base_seed, int choice_idx)
{
    return base_seed != 0 ? (base_seed + static_cast<uint64_t>(choice_idx)) : resolve_seed(0);
}

std::string sse_usage_done_tail(const std::string &req_id, const std::string &model_name, bool include_usage,
                                size_t prompt_tokens, size_t completion_tokens)
{
    std::string tail;
    if (include_usage) {
        const auto created = static_cast<int64_t>(
            std::chrono::duration_cast<std::chrono::seconds>(std::chrono::system_clock::now().time_since_epoch())
                .count());
        nlohmann::json usage_chunk = {{"id", req_id},
                                      {"object", "chat.completion.chunk"},
                                      {"created", created},
                                      {"model", model_name},
                                      {"choices", nlohmann::json::array()},
                                      {"usage",
                                       {{"prompt_tokens", prompt_tokens},
                                        {"completion_tokens", completion_tokens},
                                        {"total_tokens", prompt_tokens + completion_tokens}}}};
        tail += "data: " + usage_chunk.dump() + "\n\n";
    }
    tail += "data: [DONE]\n\n";
    return tail;
}

/// Fill a GenParams for the continuous-batching scheduler from the same
/// request fields the legacy generate_llama/stream_llama path uses.
GenParams make_gen_params(size_t max_new, float temp, int top_k, float top_p, uint64_t seed,
                          const std::vector<std::string> &stop, float freq, float pres, int top_logprobs,
                          bool prepend_bos, bool stream, bool include_usage, uint64_t timeout_ms,
                          const std::string &req_id, const std::string &model_name, const nlohmann::json *json_schema,
                          int choice_index = 0, bool emit_done = true)
{
    GenParams gp;
    gp.max_new_tokens = max_new;
    gp.temperature = temp;
    gp.top_k = top_k;
    gp.top_p = top_p;
    gp.seed = seed;
    gp.stop = stop;
    gp.frequency_penalty = freq;
    gp.presence_penalty = pres;
    gp.top_logprobs = top_logprobs;
    gp.prepend_bos = prepend_bos;
    gp.stream = stream;
    gp.include_usage = include_usage;
    gp.timeout_ms = timeout_ms;
    gp.req_id = req_id;
    gp.model_name = model_name;
    if (json_schema != nullptr) {
        gp.json_schema = *json_schema;
    }
    gp.choice_index = choice_index;
    gp.emit_done = emit_done;
    return gp;
}

struct GenSubmitResult
{
    bool has_scheduler = false;
    std::shared_ptr<GenSlot> slot;
};

/// Submit a LLaMA generation to the model's continuous-batching scheduler.
/// MUST be called under inference_mutex_ (find_model/lm lifetime). When
/// `has_scheduler` is true and `slot` is null, the scheduler waiting queue
/// is full (caller returns 503). When `has_scheduler` is false, the caller
/// falls back to the legacy generate_llama/stream_llama path. The returned
/// slot is consumed OUTSIDE inference_mutex_ via gen_slot_result /
/// gen_slot_stream so concurrent requests actually batch.
GenSubmitResult llama_gen_submit(LoadedModel *lm, const std::string &prompt, size_t max_new, float temp, int top_k,
                                 float top_p, uint64_t seed, const std::vector<std::string> &stop, float freq,
                                 float pres, int top_logprobs, bool prepend_bos, bool stream, bool include_usage,
                                 uint64_t timeout_ms, const std::string &req_id, const std::string &model_name,
                                 const nlohmann::json *json_schema, int choice_index = 0, bool emit_done = true)
{
    if (!lm || !lm->scheduler) return {false, nullptr};
    auto slot = lm->scheduler->submit(
        prompt, make_gen_params(max_new, temp, top_k, top_p, seed, stop, freq, pres, top_logprobs, prepend_bos, stream,
                                include_usage, timeout_ms, req_id, model_name, json_schema, choice_index, emit_done));
    return {true, std::move(slot)};
}

}  // namespace

/// body.value() throws nlohmann::json::type_error on a JSON type mismatch
/// (e.g. "max_tokens": "abc"), which would surface as a 500 via the exception
/// handler. This variant reports the mismatch through `types_ok` so handlers
/// can answer a clean 400. Absent/null keys yield the fallback.
template <typename T>
T field_or(const nlohmann::json &body, const char *key, const T &fallback, bool &types_ok)
{
    const auto it = body.find(key);
    if (it == body.end() || it->is_null()) {
        return fallback;
    }
    try {
        return it->get<T>();
    }
    catch (const nlohmann::json::exception &) {
        types_ok = false;
        return fallback;
    }
}

/// OpenAI-shaped error body {"error":{"message","type","param","code"}}.
/// `param`/`code` are emitted as null when not applicable, matching the
/// OpenAI API error schema.
nlohmann::json openai_error_json(const std::string &message, const std::string &type, const std::string &param = {},
                                 const std::string &code = {})
{
    nlohmann::json err;
    err["message"] = message;
    err["type"] = type;
    err["param"] = param.empty() ? nlohmann::json() : nlohmann::json(param);
    err["code"] = code.empty() ? nlohmann::json() : nlohmann::json(code);
    return nlohmann::json{{"error", err}};
}

/// Hard cap on client-requested completion length. Without it a single
/// request (e.g. max_tokens = -1, which wraps to SIZE_MAX) pins
/// inference_mutex_ — and the GPU — indefinitely.
constexpr size_t kMaxNewTokens = 32768;
/// Cap on the number of inputs accepted by /v1/embeddings per request.
constexpr size_t kMaxEmbeddingInputs = 256;
/// Cap on HTTP request bodies. httplib buffers the whole body before the
/// handler runs; without a limit a single POST can exhaust memory. 32 MiB
/// is far beyond any context window the context guard would accept.
constexpr size_t kMaxRequestBodyBytes = 32u * 1024u * 1024u;

/// Bearer token required on model-management routes (POST /v1/models/load,
/// DELETE /v1/models/{id}) when the SERIUS_ADMIN_TOKEN env var is set.
/// Empty env = open mode, kept for local development.
std::string admin_token()
{
    const char *t = std::getenv("SERIUS_ADMIN_TOKEN");
    return t ? std::string(t) : std::string();
}

void append_csv_tokens(const std::string &csv, std::vector<std::string> &out)
{
    size_t pos = 0;
    while (pos <= csv.size()) {
        const size_t comma = csv.find(',', pos);
        std::string item = csv.substr(pos, comma == std::string::npos ? std::string::npos : comma - pos);
        while (!item.empty() && (item.front() == ' ' || item.front() == '\t')) item.erase(item.begin());
        while (!item.empty() && (item.back() == ' ' || item.back() == '\t')) item.pop_back();
        if (!item.empty()) {
            out.push_back(std::move(item));
        }
        if (comma == std::string::npos) {
            break;
        }
        pos = comma + 1;
    }
}

std::string extract_http_api_key(const httplib::Request &req)
{
    const std::string auth = req.get_header_value("Authorization");
    const std::string prefix = "Bearer ";
    if (auth.size() > prefix.size() && auth.rfind(prefix, 0) == 0) {
        return auth.substr(prefix.size());
    }
    const std::string xkey = req.get_header_value("X-API-Key");
    if (!xkey.empty()) {
        return xkey;
    }
    return {};
}

bool token_matches(const std::string &presented, const std::string &expected)
{
    if (presented.size() != expected.size()) {
        return false;
    }
    uint8_t diff = 0;
    for (size_t i = 0; i < expected.size(); ++i) {
        diff |= static_cast<uint8_t>(presented[i] ^ expected[i]);
    }
    return diff == 0;
}

/// Returns true and fills `res` with 401 when the request lacks a valid
/// admin token. No-op (returns true) when SERIUS_ADMIN_TOKEN is unset.
bool admin_authorized(const httplib::Request &req, httplib::Response &res)
{
    const std::string token = admin_token();
    if (token.empty()) {
        return true;
    }
    const std::string auth = req.get_header_value("Authorization");
    const std::string prefix = "Bearer ";
    const bool ok = auth.rfind(prefix, 0) == 0 && token_matches(auth.substr(prefix.size()), token);
    if (!ok) {
        res.status = 401;
        res.set_content(
            nlohmann::json{{"error", {{"message", "admin token required"}, {"type", "authentication_error"}}}}.dump(),
            "application/json");
    }
    return ok;
}

/// When SERIUS_MODEL_ROOTS is set (';'-separated directories), a model path
/// must canonicalize inside one of them. Unset = any existing path allowed.
bool model_path_allowed(const std::string &path)
{
    const char *roots = std::getenv("SERIUS_MODEL_ROOTS");
    if (!roots || !*roots) {
        return true;
    }
    std::error_code ec;
    const auto canon = std::filesystem::weakly_canonical(path, ec);
    if (ec) {
        return false;
    }
    std::string list(roots);
    size_t pos = 0;
    while (pos <= list.size()) {
        const size_t sep = list.find(';', pos);
        std::string root = list.substr(pos, sep == std::string::npos ? sep : sep - pos);
        pos = sep == std::string::npos ? list.size() + 1 : sep + 1;
        if (root.empty()) {
            continue;
        }
        std::error_code ec2;
        const auto root_canon = std::filesystem::weakly_canonical(root, ec2);
        if (ec2) {
            continue;
        }
        const auto &c = canon.string();
        const auto &r = root_canon.string();
        if (c == r || (c.size() > r.size() && c.compare(0, r.size(), r) == 0 &&
                       (r.back() == '/' || r.back() == '\\' || c[r.size()] == '/' || c[r.size()] == '\\'))) {
            return true;
        }
    }
    return false;
}

}  // namespace

Server::Server(uint16_t port) : Server(ServerConfig{port}) {}

LoadedModel::~LoadedModel() = default;

Server::Server(const ServerConfig &config)
    : port_(config.port),
      host_(config.host),
      config_(config),
      model_name_(config.model_name),
      model_type_(config.model_type),
      metrics_(std::make_unique<InferenceMetrics>())
{
    if (!config_.api_keys.empty()) {
        for (const auto &k : config_.api_keys) {
            if (!k.empty()) {
                effective_api_keys_.push_back(k);
            }
        }
    } else if (const char *env_keys = std::getenv("SERIUS_API_KEY"); env_keys && *env_keys) {
        append_csv_tokens(env_keys, effective_api_keys_);
    }

    double rps = config_.rate_limit_rps;
    if (rps <= 0.0) {
        if (const char *env_rps = std::getenv("SERIUS_RATE_LIMIT_RPS"); env_rps && *env_rps) {
            rps = std::atof(env_rps);
        }
    }
    if (rps > 0.0) {
        size_t burst = config_.rate_limit_burst;
        if (burst == 0) {
            if (const char *env_burst = std::getenv("SERIUS_RATE_LIMIT_BURST"); env_burst && *env_burst) {
                const long long b = std::atoll(env_burst);
                if (b > 0) burst = static_cast<size_t>(b);
            }
        }
        rate_limiter_ = std::make_unique<TokenBucketLimiter>(rps, burst);
    }

    if (config_.enable_guardrails) {
        for (const auto &phrase : config_.guardrail_phrases) {
            guardrails_.add_blocklist_phrase(phrase);
        }
    }
    if (!config_.model_path.empty()) {
        load_model(config_.model_path, config_.model_type, config_.model_name);
    }
}

Server::~Server() = default;

LoadedModel Server::load_llama_gguf(const std::string &gguf_path)
{
    LoadedModel entry;
    entry.type = "llama";

    auto tokenizer = std::make_unique<BPETokenizer>();

    // Prefer a JSON tokenizer next to the GGUF; fall back to the
    // tokenizer metadata embedded in the GGUF itself.
    const std::string dir = std::filesystem::path(gguf_path).parent_path().string();
    std::string vocab_path = dir + "/tokenizer.json";
    if (!std::filesystem::exists(vocab_path)) {
        vocab_path = dir + "/vocab.json";
    }
    if (std::filesystem::exists(vocab_path)) {
        tokenizer->load(vocab_path);
    }
    if (tokenizer->vocab_size() <= 260) {
        auto tok_data = io::load_gguf_tokenizer(gguf_path);
        if (tok_data.valid) {
            tokenizer->load_from_gguf(tok_data);
        }
    }

    model::LLamaConfig config;
    const auto mc = io::gguf_to_model_config(gguf_path);
    if (mc.vocab_size > 0) {
        config.vocab_size = mc.vocab_size;
        config.hidden_size = mc.d_model;
        config.num_hidden_layers = mc.n_layers;
        config.num_attention_heads = mc.n_heads;
        config.num_key_value_heads = mc.n_kv_heads;
        config.head_dim = mc.head_dim;
        config.intermediate_size = mc.d_ff;
        config.max_position_embeddings = mc.max_seq_len;
        config.rotary_dimension_count = mc.rope_dimension_count;
        config.rope_theta = mc.rope_theta;
        config.rms_norm_eps = mc.rms_norm_eps;
        config.sliding_window_size = mc.sliding_window_size;
        config.attention_softcap = mc.attention_softcap;
        config.logit_softcap = mc.logit_softcap;
        config.embedding_scale = mc.embedding_scale;
        config.norm_weight_offset = mc.norm_weight_offset;
        config.partial_rotary = mc.partial_rotary;
        config.moe_enabled = mc.moe_enabled;
        config.num_experts = mc.num_experts;
        config.moe_top_k = mc.top_k;
        config.moe_expert_intermediate_size = mc.moe_expert_intermediate_size;
        config.moe_shared_intermediate_size = mc.moe_shared_intermediate_size;
        config.moe_enabled = mc.moe_enabled;
        config.num_experts = mc.num_experts;
        config.moe_top_k = mc.top_k;
        if (tokenizer->vocab_size() > 0) {
            config.vocab_size = tokenizer->vocab_size();
        }
    }
    if (config.vocab_size == 0) {
        config.vocab_size = tokenizer->vocab_size() > 0 ? tokenizer->vocab_size() : 32000;
    }

    // Detect architecture from GGUF metadata so LLaMABlock::forward can branch
    // on Gemma/Mistral/Phi vs the default LLaMA path.
    if (!gguf_path.empty()) {
        const std::string arch = io::gguf_architecture(gguf_path);
        if (arch == "gemma") {
            config.architecture = model::ModelArchitecture::kGemma;
        } else if (arch == "gemma2") {
            config.architecture = model::ModelArchitecture::kGemma2;
        } else if (arch == "mixtral") {
            config.architecture = model::ModelArchitecture::kMoE;
        } else if (arch == "mistral") {
            config.architecture = model::ModelArchitecture::kMistral;
        } else if (arch == "phi" || arch == "phi2" || arch == "phi3") {
            config.architecture = model::ModelArchitecture::kPhi;
        } else if (arch.find("moe") != std::string::npos ||
                   arch.find("expert") != std::string::npos) {
            config.architecture = model::ModelArchitecture::kMoE;
        } else if (arch.find("moe") != std::string::npos ||
                   arch.find("expert") != std::string::npos) {
            config.architecture = model::ModelArchitecture::kMoE;
        } else {
            config.architecture = model::ModelArchitecture::kLlama;
        }
    }

    entry.llama = std::make_unique<model::LLaMAModel>(config);
    const bool weights_ok = io::load_llama_weights_from_gguf_file(gguf_path, entry.llama.get());
    if (!weights_ok) {
        // Refuse to publish a model with random weights: a corrupt or
        // unreadable GGUF must fail the load, not serve garbage.
        spdlog::error("GGUF weight loading failed for {} — model rejected", gguf_path);
        entry.llama.reset();
        return entry;
    }
    entry.tokenizer = std::move(tokenizer);
    entry.kv_cache = std::make_unique<infer::KVCache>();

    maybe_offload_to_gpu(*entry.llama);
    maybe_create_gen_scheduler(entry);
    return entry;
}

void Server::maybe_create_gen_scheduler(LoadedModel &entry)
{
    if (config_.max_batch > 1 && entry.llama && entry.tokenizer) {
        entry.scheduler =
            std::make_unique<LlamaGenScheduler>(*entry.llama, *entry.tokenizer, config_.max_batch, config_.max_waiting,
                                                metrics_.get(), config_.slot_timeout_ms);
        spdlog::info("Continuous batching enabled: max_batch={}, max_waiting={}, slot_timeout_ms={}", config_.max_batch,
                     config_.max_waiting, config_.slot_timeout_ms);
        // Decode routing (llama_decode_batch): single-slot steps keep the
        // CUDA graph; multi-slot steps use the fused M×1 path (F4a) when the
        // layout is eligible, eager per-slot decode otherwise.
        if (entry.llama->embed_tokens() && entry.llama->embed_tokens()->data.is_gpu()) {
            spdlog::warn(
                "--max-batch {} on a GPU-resident model: multi-slot decode uses "
                "fused batched kernels when eligible, eager per-slot decode "
                "otherwise — single-slot steps still take the CUDA graph",
                config_.max_batch);
        }
    }
}

void Server::maybe_offload_to_gpu(model::LLaMAModel &model)
{
    if (config_.gpu_mode == ServerConfig::GpuMode::kCpu) {
        return;
    }
    // --gpu-layers N: partial offload (GPU prefix + CPU suffix). Returns
    // false for N >= layer count, which falls through to the full offload.
    if (config_.gpu_layers > 0 && infer::offload_llama_model_partial(model, static_cast<size_t>(config_.gpu_layers))) {
        spdlog::info("LLaMA model partial offload: {} layers on GPU, rest CPU", config_.gpu_layers);
        return;
    }
    const auto mode =
        (config_.gpu_mode == ServerConfig::GpuMode::kCuda) ? infer::LlamaGpuMode::kCuda : infer::LlamaGpuMode::kAuto;
    const auto dec = infer::resolve_llama_gpu(model, mode);

    // --gpu-layers auto (< 0, the default): the full model doesn't fit —
    // offload the largest leading-layer prefix that does instead of
    // dropping to CPU. Also covers forced cuda with insufficient VRAM.
    if (config_.gpu_layers < 0 && dec.fit == infer::LlamaGpuFit::kInsufficientVram) {
        const size_t n = infer::plan_partial_gpu_layers(model);
        if (n > 0 && n < model.layers().size() && infer::offload_llama_model_partial(model, n)) {
            spdlog::info("LLaMA model auto partial offload: {} layers on GPU, rest CPU", n);
            return;
        }
    }

    if (!dec.use_gpu) {
        if (dec.fit == infer::LlamaGpuFit::kInsufficientVram) {
            spdlog::warn(
                "Model ~{:.1f}B params needs ~{:.1f} GiB VRAM but only "
                "{:.1f} GiB free — staying on CPU ({})",
                dec.est_params / 1e9, dec.need_bytes / 1073741824.0, dec.free_bytes / 1073741824.0, dec.reason);
        } else {
            spdlog::info("LLaMA model stays on CPU ({})", dec.reason);
        }
        return;
    }
    if (dec.fit == infer::LlamaGpuFit::kInsufficientVram) {
        spdlog::warn(
            "GPU forced but estimate needs ~{:.1f} GiB vs {:.1f} GiB free — "
            "attempting offload anyway",
            dec.need_bytes / 1073741824.0, dec.free_bytes / 1073741824.0);
    }
    try {
        if (infer::offload_llama_model_to_gpu(model)) {
            spdlog::info(
                "LLaMA model ~{:.1f}B params offloaded to GPU "
                "(~{:.1f} GiB VRAM, {})",
                dec.est_params / 1e9, dec.need_bytes / 1073741824.0, dec.reason);
        }
    }
    catch (const std::exception &e) {
        spdlog::error("GPU offload failed ({}): {} — staying on CPU", dec.reason, e.what());
    }
}

namespace {

/// Derive a registry name from a model path: directory name for dirs,
/// file stem for .gguf, parent dir name for config files. Empty if the
/// path gives no usable name.
std::string derive_model_name(const std::string &path)
{
    namespace fs = std::filesystem;
    if (path.empty()) {
        return "";
    }
    const fs::path p(path);
    std::error_code ec;
    if (fs::is_regular_file(p, ec)) {
        if (p.extension() == ".gguf") {
            return p.stem().string();
        }
        return p.parent_path().filename().string();
    }
    return p.filename().string();
}

}  // namespace

std::string Server::pick_model_name(const std::string &explicit_name, const std::string &derived)
{
    std::string base;
    if (!explicit_name.empty() && explicit_name != "default") {
        base = explicit_name;
    } else if (!derived.empty()) {
        base = derived;
    } else if (model_name_ != "default") {
        base = model_name_;
    } else {
        base = "model";
    }

    std::string candidate = base;
    for (int i = 2; models_.count(candidate) != 0; ++i) {
        candidate = base + "-" + std::to_string(i);
    }
    return candidate;
}

LoadedModel Server::load_llama_dir(const std::string &model_dir_or_config)
{
    LoadedModel entry;
    entry.type = "llama";

    std::string model_dir = ".";
    std::string actual_config_path = model_dir_or_config;

    if (!model_dir_or_config.empty()) {
        if (std::filesystem::is_directory(model_dir_or_config)) {
            model_dir = model_dir_or_config;
            actual_config_path = model_dir_or_config + "/config.json";
        } else {
            size_t pos = model_dir_or_config.find_last_of("/\\");
            if (pos != std::string::npos) {
                model_dir = model_dir_or_config.substr(0, pos);
            } else {
                model_dir = ".";
            }
        }
    }

    // First .gguf inside the model dir (GGUF-only distributions have no
    // config.json / safetensors; it provides config, tokenizer and weights).
    std::string dir_gguf;
    bool dir_has_weight_files = false;
    if (!model_dir.empty() && std::filesystem::is_directory(model_dir)) {
        for (const auto &dir_entry : std::filesystem::directory_iterator(model_dir)) {
            std::string p = dir_entry.path().string();
            if (p.size() >= 5 && p.compare(p.size() - 5, 5, ".gguf") == 0) {
                dir_gguf = p;
                dir_has_weight_files = true;
                break;
            }
            if (p.size() >= 12 && p.compare(p.size() - 12, 12, ".safetensors") == 0) {
                dir_has_weight_files = true;
            }
        }
    }

    model::LLamaConfig config;
    bool vocab_known = false;
    const bool has_config_json = actual_config_path.size() >= 5 &&
                                 actual_config_path.compare(actual_config_path.size() - 5, 5, ".json") == 0 &&
                                 std::filesystem::exists(actual_config_path);
    if (has_config_json) {
        config = io::load_llama_config(actual_config_path);
        vocab_known = config.vocab_size > 0;
    } else if (!dir_gguf.empty()) {
        const auto mc = io::gguf_to_model_config(dir_gguf);
        if (mc.vocab_size > 0) {
            config.vocab_size = mc.vocab_size;
            config.hidden_size = mc.d_model;
            config.num_hidden_layers = mc.n_layers;
            config.num_attention_heads = mc.n_heads;
            config.num_key_value_heads = mc.n_kv_heads;
            config.head_dim = mc.head_dim;
            config.intermediate_size = mc.d_ff;
            config.max_position_embeddings = mc.max_seq_len;
            config.rotary_dimension_count = mc.rope_dimension_count;
            config.rope_theta = mc.rope_theta;
            config.rms_norm_eps = mc.rms_norm_eps;
            config.sliding_window_size = mc.sliding_window_size;
            config.attention_softcap = mc.attention_softcap;
            config.logit_softcap = mc.logit_softcap;
            config.embedding_scale = mc.embedding_scale;
            config.norm_weight_offset = mc.norm_weight_offset;
            config.partial_rotary = mc.partial_rotary;
            config.moe_enabled = mc.moe_enabled;
            config.num_experts = mc.num_experts;
            config.moe_top_k = mc.top_k;
            config.moe_expert_intermediate_size = mc.moe_expert_intermediate_size;
            config.moe_shared_intermediate_size = mc.moe_shared_intermediate_size;
            // Detect architecture from GGUF metadata so LLaMABlock::forward can
            // branch on Gemma/Mistral/Phi vs the default LLaMA path.
            const std::string arch = io::gguf_architecture(dir_gguf);
            if (arch == "gemma") {
                config.architecture = model::ModelArchitecture::kGemma;
            } else if (arch == "gemma2") {
                config.architecture = model::ModelArchitecture::kGemma2;
            } else if (arch == "mixtral") {
                config.architecture = model::ModelArchitecture::kMoE;
            } else if (arch == "mistral") {
                config.architecture = model::ModelArchitecture::kMistral;
            } else if (arch == "phi" || arch == "phi2" || arch == "phi3") {
                config.architecture = model::ModelArchitecture::kPhi;
            } else if (arch == "mixtral" || arch.find("moe") != std::string::npos ||
                       arch.find("expert") != std::string::npos) {
                config.architecture = model::ModelArchitecture::kMoE;
            } else {
                config.architecture = model::ModelArchitecture::kLlama;
            }
            vocab_known = true;
        }
    }
    if (config.vocab_size == 0) {
        config.vocab_size = 32000;
    }

    entry.tokenizer = std::make_unique<BPETokenizer>();
    std::string vocab_path = model_dir + "/vocab.json";
    if (!std::filesystem::exists(vocab_path)) {
        vocab_path = model_dir + "/tokenizer.json";
    }
    if (std::filesystem::exists(vocab_path)) {
        entry.tokenizer->load(vocab_path);
    }
    if (entry.tokenizer->vocab_size() <= 260 && !dir_gguf.empty()) {
        auto tok_data = io::load_gguf_tokenizer(dir_gguf);
        if (tok_data.valid) {
            entry.tokenizer->load_from_gguf(tok_data);
        }
    }
    if (!vocab_known && entry.tokenizer->vocab_size() > 0) {
        config.vocab_size = entry.tokenizer->vocab_size();
    }

    entry.llama = std::make_unique<model::LLaMAModel>(config);
    bool weights_loaded = false;
    if (!model_dir.empty() && std::filesystem::is_directory(model_dir)) {
        weights_loaded = io::load_llama_weights_from_dir(model_dir, entry.llama.get());
    }
    if (!weights_loaded && !dir_gguf.empty()) {
        weights_loaded = io::load_llama_weights_from_gguf_file(dir_gguf, entry.llama.get());
    }
    // Weight files were present but nothing loaded (corrupt, wrong shape,
    // incomplete coverage): reject the model instead of serving random
    // weights. A directory with no weight files at all keeps the previous
    // config-only behavior.
    if (!weights_loaded && dir_has_weight_files) {
        spdlog::error("Weight loading failed for {} — model rejected", model_dir_or_config);
        entry.llama.reset();
        return entry;
    }
    entry.kv_cache = std::make_unique<infer::KVCache>();

    maybe_offload_to_gpu(*entry.llama);
    maybe_create_gen_scheduler(entry);
    return entry;
}

LoadedModel Server::load_transformer_entry(const std::string &model_dir_or_config)
{
    LoadedModel entry;
    entry.type = "transformer";

    model::ModelConfig config;
    if (!model_dir_or_config.empty() && std::filesystem::exists(model_dir_or_config)) {
        config = io::load_model_config(model_dir_or_config);
    } else {
        config.vocab_size = 320;
        config.d_model = 64;
        config.n_heads = 2;
        config.n_layers = 2;
        config.d_ff = 128;
        config.max_seq_len = 64;
    }
    config.normalize_moe();
    entry.transformer = std::make_unique<model::TransformerModel>(config);
    entry.tokenizer = std::make_unique<BPETokenizer>();
    return entry;
}

bool Server::load_model(const std::string &model_dir_or_config, const std::string &type, const std::string &name)
{
    // Serialize loads against each other, but NOT against inference: the
    // slow weight loading below runs without inference_mutex_ so other
    // models keep serving requests. Only the registry insert is locked.
    std::lock_guard<std::mutex> load_lock(load_mutex_);

    LoadedModel entry;
    if (type == "llama") {
        const bool is_gguf = !model_dir_or_config.empty() && model_dir_or_config.size() >= 5 &&
                             model_dir_or_config.compare(model_dir_or_config.size() - 5, 5, ".gguf") == 0 &&
                             std::filesystem::is_regular_file(model_dir_or_config);
        entry = is_gguf ? load_llama_gguf(model_dir_or_config) : load_llama_dir(model_dir_or_config);
        if (!entry.llama) {
            return false;
        }
    } else if (type == "transformer") {
        entry = load_transformer_entry(model_dir_or_config);
        if (!entry.transformer) {
            return false;
        }
    } else {
        return false;
    }

    // Registry insert: brief critical section. pick_model_name reads
    // models_, so it must run under inference_mutex_.
    std::string entry_name;
    {
        std::lock_guard<std::mutex> lock(inference_mutex_);
        model_type_ = type;
        entry.name = pick_model_name(name, derive_model_name(model_dir_or_config));
        entry.created = static_cast<int64_t>(
            std::chrono::duration_cast<std::chrono::seconds>(std::chrono::system_clock::now().time_since_epoch())
                .count());
        entry_name = entry.name;
        models_[entry_name] = std::move(entry);
        last_loaded_name_ = entry_name;

        if (model_name_ == "default" && models_.size() == 1) {
            model_name_ = entry_name;
        }
    }
    spdlog::info("Model '{}' loaded (type {})", entry_name, type);
    return true;
}

bool Server::unload_model(const std::string &name)
{
    std::lock_guard<std::mutex> lock(inference_mutex_);
    return models_.erase(name) > 0;
}

LoadedModel *Server::find_model(const std::string &name)
{
    if (models_.empty()) {
        return nullptr;
    }
    if (!name.empty() && name != model_name_) {
        auto it = models_.find(name);
        return it == models_.end() ? nullptr : &it->second;
    }
    auto it = models_.find(model_name_);
    if (it != models_.end()) {
        return &it->second;
    }
    return &models_.begin()->second;
}

void Server::set_llama_model(std::unique_ptr<model::LLaMAModel> model, std::unique_ptr<BPETokenizer> tokenizer)
{
    std::lock_guard<std::mutex> lock(inference_mutex_);
    LoadedModel entry;
    entry.name = model_name_;
    entry.type = "llama";
    entry.created = static_cast<int64_t>(
        std::chrono::duration_cast<std::chrono::seconds>(std::chrono::system_clock::now().time_since_epoch()).count());
    entry.llama = std::move(model);
    auto it = models_.find(entry.name);
    if (tokenizer) {
        entry.tokenizer = std::move(tokenizer);
    } else if (it != models_.end() && it->second.tokenizer) {
        entry.tokenizer = std::move(it->second.tokenizer);
    } else {
        entry.tokenizer = std::make_unique<BPETokenizer>();
    }
    entry.kv_cache = std::make_unique<infer::KVCache>();
    maybe_create_gen_scheduler(entry);
    models_[entry.name] = std::move(entry);
    model_type_ = "llama";
}

void Server::set_transformer_model(std::unique_ptr<model::TransformerModel> model,
                                   std::unique_ptr<BPETokenizer> tokenizer)
{
    std::lock_guard<std::mutex> lock(inference_mutex_);
    LoadedModel entry;
    entry.name = model_name_;
    entry.type = "transformer";
    entry.created = static_cast<int64_t>(
        std::chrono::duration_cast<std::chrono::seconds>(std::chrono::system_clock::now().time_since_epoch()).count());
    entry.transformer = std::move(model);
    auto it = models_.find(entry.name);
    if (tokenizer) {
        entry.tokenizer = std::move(tokenizer);
    } else if (it != models_.end() && it->second.tokenizer) {
        entry.tokenizer = std::move(it->second.tokenizer);
    } else {
        entry.tokenizer = std::make_unique<BPETokenizer>();
    }
    models_[entry.name] = std::move(entry);
    model_type_ = "transformer";
}

bool Server::has_model() const
{
    std::lock_guard<std::mutex> lock(inference_mutex_);
    return !models_.empty();
}

void Server::set_model_name(const std::string &name)
{
    std::lock_guard<std::mutex> lock(inference_mutex_);
    model_name_ = name;
}

std::string Server::model_name() const
{
    std::lock_guard<std::mutex> lock(inference_mutex_);
    return model_name_;
}

InferenceMetrics &Server::metrics()
{
    return *metrics_;
}

bool Server::check_api_key_value(const std::string &presented) const
{
    if (effective_api_keys_.empty()) {
        return true;
    }
    if (presented.empty()) {
        return false;
    }
    // Check every key without short-circuiting so key count/index doesn't leak via timing.
    bool matched = false;
    for (const auto &expected : effective_api_keys_) {
        if (token_matches(presented, expected)) {
            matched = true;
        }
    }
    return matched;
}

std::vector<GenerationResult> Server::execute_completion_batch(const CompletionBatchSpec &spec, int &http_status,
                                                                 std::string &err_json)
{
    http_status = 200;
    const nlohmann::json *grammar_schema =
        spec.response_format.schema.is_object() ? &spec.response_format.schema : nullptr;
    const uint64_t wait_ms = spec.timeout_ms > 0 ? spec.timeout_ms : config_.slot_timeout_ms;

    std::vector<GenerationResult> results(static_cast<size_t>(spec.n_choices));

    std::unique_lock<std::mutex> lock(inference_mutex_);
    const auto t_start = std::chrono::steady_clock::now();
    metrics_->on_request_start();

    LoadedModel *lm = find_model(spec.requested_model);
    std::vector<std::shared_ptr<GenSlot>> slots;
    bool used_scheduler = false;

    if (lm && lm->llama && lm->tokenizer && lm->kv_cache && lm->scheduler) {
        used_scheduler = true;
        slots.reserve(static_cast<size_t>(spec.n_choices));
        for (int i = 0; i < spec.n_choices; ++i) {
            auto sub = llama_gen_submit(lm, spec.prompt, spec.max_new, spec.temp, spec.top_k, spec.top_p,
                                        choice_seed(spec.seed, i), spec.stop, spec.frequency_penalty,
                                        spec.presence_penalty, spec.top_logprobs, spec.prepend_bos, false, false,
                                        spec.timeout_ms, "", spec.requested_model, grammar_schema, i, true);
            if (!sub.slot) {
                for (auto &prev : slots) {
                    if (prev) prev->cancel();
                }
                lock.unlock();
                metrics_->on_request_end(0.0f);
                http_status = 503;
                err_json = openai_error_json("generation queue is full", "server_busy", "", "queue_full").dump();
                return {};
            }
            slots.push_back(std::move(sub.slot));
        }
    }

    if (used_scheduler) {
        lock.unlock();
        for (int i = 0; i < spec.n_choices; ++i) {
            results[static_cast<size_t>(i)] = gen_slot_result(slots[static_cast<size_t>(i)], wait_ms);
        }
    } else if (lm && lm->llama && lm->tokenizer && lm->kv_cache) {
        for (int i = 0; i < spec.n_choices; ++i) {
            infer::Sampler sampler(spec.temp, spec.top_k, spec.top_p, choice_seed(spec.seed, i));
            results[static_cast<size_t>(i)] =
                generate_llama(*lm->llama, *lm->tokenizer, spec.prompt, spec.max_new, sampler, *lm->kv_cache,
                               metrics_.get(), &lm->cached_token_ids, spec.prepend_bos, spec.stop,
                               spec.frequency_penalty, spec.presence_penalty, spec.top_logprobs, grammar_schema);
        }
    } else if (lm && lm->transformer && lm->tokenizer) {
        for (int i = 0; i < spec.n_choices; ++i) {
            infer::Sampler sampler(spec.temp, spec.top_k, spec.top_p, choice_seed(spec.seed, i));
            results[static_cast<size_t>(i)] =
                generate_transformer(*lm->transformer, *lm->tokenizer, spec.prompt, spec.max_new, sampler, metrics_.get());
        }
    } else {
        for (int i = 0; i < spec.n_choices; ++i) {
            results[static_cast<size_t>(i)] = fallback_generation(spec.fallback_prompt);
        }
    }

    // JSON mode: validate each choice and retry once with a corrective suffix
    // when it is not parseable JSON.
    if (spec.response_format.kind != ResponseFormat::Kind::None) {
        const bool require_obj = spec.response_format.kind == ResponseFormat::Kind::JsonObject;
        for (int i = 0; i < spec.n_choices; ++i) {
            auto &gen_res = results[static_cast<size_t>(i)];
            if (gen_res.finish_reason == "timeout" || gen_res.finish_reason == "cancelled" ||
                json_output_valid(gen_res.text, require_obj)) {
                continue;
            }
            GenSubmitResult retry_sub;
            {
                std::lock_guard<std::mutex> relock(inference_mutex_);
                lm = find_model(spec.requested_model);
                if (lm && lm->llama && lm->tokenizer && lm->kv_cache) {
                    const std::string retry_prompt = spec.prompt + json_retry_suffix(spec.is_chatml);
                    if (lm->scheduler) {
                        retry_sub = llama_gen_submit(lm, retry_prompt, spec.max_new, spec.temp, spec.top_k, spec.top_p,
                                                     choice_seed(spec.seed, i), spec.stop, spec.frequency_penalty,
                                                     spec.presence_penalty, spec.top_logprobs, spec.prepend_bos, false,
                                                     false, spec.timeout_ms, "", spec.requested_model, grammar_schema,
                                                     i, true);
                    } else {
                        infer::Sampler sampler(spec.temp, spec.top_k, spec.top_p, choice_seed(spec.seed, i));
                        gen_res = generate_llama(*lm->llama, *lm->tokenizer, retry_prompt, spec.max_new, sampler,
                                                 *lm->kv_cache, metrics_.get(), &lm->cached_token_ids, spec.prepend_bos,
                                                 spec.stop, spec.frequency_penalty, spec.presence_penalty,
                                                 spec.top_logprobs, grammar_schema);
                    }
                }
            }
            if (retry_sub.slot) {
                gen_res = gen_slot_result(retry_sub.slot, wait_ms);
            }
        }
    }

    const auto t_end = std::chrono::steady_clock::now();
    metrics_->on_request_end(std::chrono::duration<float>(t_end - t_start).count());

    for (auto &gen_res : results) {
        if (gen_res.finish_reason == "timeout") {
            http_status = 504;
            err_json = openai_error_json("generation timed out", "timeout_error", "", "timeout").dump();
            return {};
        }
        if (config_.enable_guardrails && !guardrails_.check_response(gen_res.text)) {
            gen_res.text = "[blocked by guardrails]";
            gen_res.finish_reason = "content_filter";
        }
    }
    return results;
}

void Server::stream_completion_batch(const CompletionBatchSpec &spec, httplib::DataSink &sink)
{
    const nlohmann::json *grammar_schema =
        spec.response_format.schema.is_object() ? &spec.response_format.schema : nullptr;

    std::unique_lock<std::mutex> lock(inference_mutex_);
    const auto t_start = std::chrono::steady_clock::now();
    metrics_->on_request_start();

    try {
        LoadedModel *lm = find_model(spec.requested_model);
        if (lm && lm->llama && lm->tokenizer && lm->kv_cache && lm->scheduler) {
            std::vector<std::shared_ptr<GenSlot>> slots;
            slots.reserve(static_cast<size_t>(spec.n_choices));
            const bool multi = spec.n_choices > 1;
            for (int i = 0; i < spec.n_choices; ++i) {
                auto sub = llama_gen_submit(
                    lm, spec.prompt, spec.max_new, spec.temp, spec.top_k, spec.top_p, choice_seed(spec.seed, i),
                    spec.stop, spec.frequency_penalty, spec.presence_penalty, spec.top_logprobs, spec.prepend_bos, true,
                    !multi && spec.include_usage, spec.timeout_ms, spec.req_id, spec.requested_model, grammar_schema,
                    i, !multi);
                if (!sub.slot) {
                    for (auto &prev : slots) {
                        if (prev) prev->cancel();
                    }
                    const std::string err =
                        "data: " +
                        openai_error_json("generation queue is full", "server_busy", "", "queue_full").dump() +
                        "\n\ndata: [DONE]\n\n";
                    sink.write(err.data(), err.size());
                    slots.clear();
                    break;
                }
                slots.push_back(std::move(sub.slot));
            }
            if (!slots.empty()) {
                // Batched path: consume outside inference_mutex_ so concurrent
                // requests overlap and all n choices decode in the batch.
                lock.unlock();
                size_t prompt_tokens = 0;
                size_t total_completion = 0;
                for (size_t i = 0; i < slots.size(); ++i) {
                    gen_slot_stream(slots[i], sink, /*close_sink=*/false);
                    std::lock_guard<std::mutex> slk(slots[i]->mu);
                    if (i == 0) prompt_tokens = slots[i]->result.prompt_tokens;
                    total_completion += slots[i]->result.completion_tokens;
                }
                if (multi) {
                    const std::string tail = sse_usage_done_tail(spec.req_id, spec.requested_model,
                                                                 spec.include_usage, prompt_tokens, total_completion);
                    sink.write(tail.data(), tail.size());
                }
            }
        } else if (lm && lm->llama && lm->tokenizer && lm->kv_cache) {
            const bool multi = spec.n_choices > 1;
            size_t prompt_tokens = 0;
            size_t total_completion = 0;
            for (int i = 0; i < spec.n_choices; ++i) {
                infer::Sampler sampler(spec.temp, spec.top_k, spec.top_p, choice_seed(spec.seed, i));
                size_t ptok = 0;
                size_t ctok = 0;
                stream_llama(*lm->llama, *lm->tokenizer, spec.prompt, spec.max_new, sampler, *lm->kv_cache, spec.req_id,
                             spec.requested_model, sink, metrics_.get(), &lm->cached_token_ids, spec.prepend_bos,
                             spec.stop, !multi && spec.include_usage, spec.frequency_penalty, spec.presence_penalty,
                             spec.top_logprobs, grammar_schema, i, !multi, &ptok, &ctok);
                if (i == 0) prompt_tokens = ptok;
                total_completion += ctok;
            }
            if (multi) {
                const std::string tail = sse_usage_done_tail(spec.req_id, spec.requested_model, spec.include_usage,
                                                             prompt_tokens, total_completion);
                sink.write(tail.data(), tail.size());
            }
        } else if (lm && lm->transformer && lm->tokenizer) {
            infer::Sampler sampler(spec.temp, spec.top_k, spec.top_p, choice_seed(spec.seed, 0));
            stream_transformer(*lm->transformer, *lm->tokenizer, spec.prompt, spec.max_new, sampler, spec.req_id,
                               spec.requested_model, sink, metrics_.get());
        } else {
            stream_fallback("Serius API is running without a loaded model. Load a model to get live completions.",
                            spec.req_id, spec.requested_model, sink);
        }
    }
    catch (const std::exception &e) {
        const std::string err = "data: " + nlohmann::json{{"error", e.what()}}.dump() + "\n\ndata: [DONE]\n\n";
        sink.write(err.data(), err.size());
    }
    catch (...) {
    }

    const auto t_end = std::chrono::steady_clock::now();
    metrics_->on_request_end(std::chrono::duration<float>(t_end - t_start).count());
    sink.done();
}

void Server::setup_routes()
{
    g_start_time = std::chrono::steady_clock::now();
    server_.set_payload_max_length(kMaxRequestBodyBytes);

    // Enforce API-key auth and per-client token-bucket rate limiting uniformly
    // across all /v1/* endpoints (/health, /metrics, and UI static files stay
    // accessible for orchestrators and browser shells).
    server_.set_pre_routing_handler([this](const httplib::Request &req, httplib::Response &res) {
        if (req.path.rfind("/v1/", 0) != 0) {
            return httplib::Server::HandlerResponse::Unhandled;
        }
        const std::string presented = extract_http_api_key(req);
        if (!effective_api_keys_.empty() && !check_api_key_value(presented)) {
            res.status = 401;
            res.set_header("WWW-Authenticate", "Bearer");
            res.set_content(
                openai_error_json("Invalid or missing API key", "authentication_error", "", "invalid_api_key").dump(),
                "application/json");
            return httplib::Server::HandlerResponse::Handled;
        }
        if (rate_limiter_) {
            const std::string bucket_key = !presented.empty()
                                               ? ("key:" + presented)
                                               : ("ip:" + (req.remote_addr.empty() ? std::string("unknown")
                                                                                   : req.remote_addr));
            const auto rl = rate_limiter_->consume(bucket_key);
            res.set_header("X-RateLimit-Limit", std::to_string(rl.limit));
            res.set_header("X-RateLimit-Remaining", std::to_string(rl.remaining));
            if (!rl.allowed) {
                metrics_->on_rate_limited();
                res.status = 429;
                res.set_header("Retry-After", std::to_string(rl.retry_after_sec));
                res.set_content(
                    openai_error_json("Rate limit exceeded", "rate_limit_error", "", "rate_limit_exceeded").dump(),
                    "application/json");
                return httplib::Server::HandlerResponse::Handled;
            }
        }
        return httplib::Server::HandlerResponse::Unhandled;
    });

#ifdef SERIUS_EXPERIMENTAL_RAG
    if (config_.rag_enabled) {
        rag::RAGRetriever::Config rcfg;
        rcfg.embedding_dim = config_.rag_embedding_dim;
        rcfg.top_k = config_.rag_top_k;
        rcfg.similarity_threshold = config_.rag_threshold;
        rcfg.chunk_size = config_.rag_chunk_size;
        rcfg.chunk_overlap = config_.rag_chunk_overlap;
        rcfg.use_hybrid = config_.rag_hybrid;
        rag_ = std::make_unique<rag::RAGRetriever>(rcfg);
        if (config_.rag_doc_embed_fn || config_.rag_query_embed_fn) {
            rag::EmbedFn doc_fn = config_.rag_doc_embed_fn;
            rag::EmbedFn query_fn = config_.rag_query_embed_fn;
            rag_->set_embedders(std::move(doc_fn), std::move(query_fn));
        }
        if (!config_.rag_index_path.empty() && std::filesystem::exists(config_.rag_index_path) &&
            rag_->load_index(config_.rag_index_path)) {
            spdlog::info("RAG index loaded: {} chunks from {}", rag_->document_ids().size(), config_.rag_index_path);
        } else {
            spdlog::info("RAG enabled (empty index, path={})", config_.rag_index_path);
        }
    }
#endif

    // Log handler exceptions and return an OpenAI-style error payload instead
    // of httplib's bare 500 + EXCEPTION_WHAT header.
    server_.set_exception_handler([](const httplib::Request &, httplib::Response &res, std::exception_ptr ep) {
        try {
            std::rethrow_exception(ep);
        }
        catch (const std::exception &e) {
            spdlog::error("Request handler exception: {}", e.what());
            res.status = 500;
            res.set_content(nlohmann::json{{"error", {{"message", e.what()}, {"type", "internal_error"}}}}.dump(),
                            "application/json");
        }
        catch (...) {
            spdlog::error("Request handler exception: unknown");
            res.status = 500;
            res.set_content("{\"error\":{\"message\":\"internal error\",\"type\":\"internal_error\"}}",
                            "application/json");
        }
    });

    // Setup static file serving for web UI
    setup_static_routes(server_, config_.ui_dir);

    server_.Get("/health", [this](const httplib::Request &req, httplib::Response &res) { handle_health(req, res); });

    server_.Get("/metrics", [this](const httplib::Request &req, httplib::Response &res) { handle_metrics(req, res); });

    server_.Get("/v1/models", [this](const httplib::Request &, httplib::Response &res) {
        nlohmann::json out;
        out["object"] = "list";
        out["data"] = nlohmann::json::array();
        const auto created_now = static_cast<int64_t>(
            std::chrono::duration_cast<std::chrono::seconds>(g_start_time.time_since_epoch()).count());

        std::lock_guard<std::mutex> lock(inference_mutex_);
        if (models_.empty()) {
            // No model loaded yet: still advertise the configured default
            // name so clients have something to select (backward compat).
            out["data"].push_back(
                {{"id", model_name_}, {"object", "model"}, {"created", created_now}, {"owned_by", "serius"}});
        } else {
            for (const auto &[name, m] : models_) {
                out["data"].push_back({{"id", name},
                                       {"object", "model"},
                                       {"created", m.created != 0 ? m.created : created_now},
                                       {"owned_by", "serius"},
                                       {"type", m.type}});
            }
        }
        res.set_content(out.dump(), "application/json");
    });

    server_.Get(R"(/v1/models/([^/]+))", [this](const httplib::Request &req, httplib::Response &res) {
        std::string requested = req.matches[1];

        std::lock_guard<std::mutex> lock(inference_mutex_);
        if (!models_.empty() && models_.find(requested) == models_.end()) {
            res.status = 404;
            res.set_content(
                nlohmann::json{
                    {"error", {{"message", "model not found: " + requested}, {"type", "invalid_request_error"}}}}
                    .dump(),
                "application/json");
            return;
        }
        nlohmann::json out;
        out["id"] = requested;
        out["object"] = "model";
        out["created"] = static_cast<int64_t>(
            std::chrono::duration_cast<std::chrono::seconds>(g_start_time.time_since_epoch()).count());
        out["owned_by"] = "serius";
        res.set_content(out.dump(), "application/json");
    });

    // Load a model at runtime: {"name"?, "path", "type"?}
    // path: directory, config.json or .gguf file. name defaults to the
    // derived path name; an explicit name that already exists -> 409.
    server_.Post("/v1/models/load", [this](const httplib::Request &req, httplib::Response &res) {
        if (!admin_authorized(req, res)) {
            return;
        }
        nlohmann::json body;
        try {
            body = nlohmann::json::parse(req.body.empty() ? "{}" : req.body);
        }
        catch (const std::exception &) {
            res.status = 400;
            res.set_content("{\"error\":{\"message\":\"Invalid JSON\"}}", "application/json");
            return;
        }

        bool load_types_ok = true;
        std::string path = field_or(body, "path", std::string(), load_types_ok);
        if (path.empty()) {
            path = field_or(body, "model", std::string(), load_types_ok);
        }
        std::string type = field_or(body, "type", std::string("llama"), load_types_ok);
        const std::string name = field_or(body, "name", std::string(), load_types_ok);
        const std::string quant = field_or(body, "quant", std::string(), load_types_ok);
        if (!load_types_ok) {
            res.status = 400;
            res.set_content("{\"error\":{\"message\":\"request fields have wrong JSON types\"}}", "application/json");
            return;
        }

        if (path.empty()) {
            res.status = 400;
            res.set_content("{\"error\":{\"message\":\"'path' is required\"}}", "application/json");
            return;
        }

        // hf://repo_id → resolve (and download if needed) the best GGUF on
        // HuggingFace Hub. Runs outside any lock: network + disk only.
        if (path.rfind("hf://", 0) == 0) {
            const std::string repo_id = path.substr(5);
            if (!hub::ModelDownloader::is_valid_repo_id(repo_id)) {
                res.status = 400;
                res.set_content(nlohmann::json{{"error",
                                                {{"message", "invalid HuggingFace repo id (expected owner/name)"},
                                                 {"type", "invalid_request_error"}}}}
                                    .dump(),
                                "application/json");
                return;
            }
            hub::ModelDownloader dl;
            std::string local_path, chosen_name;
            size_t last_logged_pct = 0;
            const hub::ProgressFn progress = [&](size_t downloaded, size_t total) {
                if (total == 0) {
                    return;
                }
                const size_t pct = downloaded * 100 / total;
                if (pct >= last_logged_pct + 10 || downloaded >= total) {
                    last_logged_pct = pct;
                    spdlog::info("hf://{} download: {}%", repo_id, pct);
                }
            };
            if (!dl.resolve_hf_gguf(repo_id, quant, local_path, chosen_name, "", progress)) {
                res.status = 400;
                res.set_content(nlohmann::json{{"error",
                                                {{"message", "failed to resolve hf://" + repo_id},
                                                 {"type", "invalid_request_error"}}}}
                                    .dump(),
                                "application/json");
                return;
            }
            spdlog::info("hf://{} resolved to {}", repo_id, local_path);
            path = local_path;
            type = "llama";  // GGUF files only load through the llama path
        }

        // Qwen2-family models run through the LLaMA path (arch details come
        // from config/metadata, not the flag).
        if (type == "qwen") {
            type = "llama";
        }
        if (type != "llama" && type != "transformer") {
            res.status = 400;
            res.set_content(
                nlohmann::json{
                    {"error", {{"message", "unsupported model type: " + type}, {"type", "invalid_request_error"}}}}
                    .dump(),
                "application/json");
            return;
        }
        std::error_code ec;
        if (!std::filesystem::exists(std::filesystem::path(path), ec)) {
            res.status = 400;
            res.set_content(
                nlohmann::json{
                    {"error", {{"message", "path does not exist: " + path}, {"type", "invalid_request_error"}}}}
                    .dump(),
                "application/json");
            return;
        }
        if (!model_path_allowed(path)) {
            res.status = 403;
            res.set_content(nlohmann::json{{"error",
                                            {{"message", "model path is outside the allowed roots"},
                                             {"type", "invalid_request_error"}}}}
                                .dump(),
                            "application/json");
            return;
        }

        {
            std::lock_guard<std::mutex> lock(inference_mutex_);
            if (!name.empty() && name != "default" && models_.count(name) != 0) {
                res.status = 409;
                res.set_content(
                    nlohmann::json{
                        {"error", {{"message", "model already loaded: " + name}, {"type", "invalid_request_error"}}}}
                        .dump(),
                    "application/json");
                return;
            }
        }

        if (!load_model(path, type, name)) {
            res.status = 500;
            res.set_content(
                nlohmann::json{{"error", {{"message", "failed to load model from: " + path}, {"type", "server_error"}}}}
                    .dump(),
                "application/json");
            return;
        }

        // load_model picked the registry name (explicit, derived or deduped).
        std::string loaded_name;
        {
            std::lock_guard<std::mutex> lock(inference_mutex_);
            loaded_name = last_loaded_name_;
        }

        nlohmann::json out;
        out["id"] = loaded_name;
        out["object"] = "model";
        out["owned_by"] = "serius";
        out["type"] = type;
        res.set_content(out.dump(), "application/json");
    });

    // Unload a model: DELETE /v1/models/{id}
    server_.Delete(R"(/v1/models/([^/]+))", [this](const httplib::Request &req, httplib::Response &res) {
        if (!admin_authorized(req, res)) {
            return;
        }
        const std::string name = req.matches[1];
        if (!unload_model(name)) {
            res.status = 404;
            res.set_content(
                nlohmann::json{{"error", {{"message", "model not found: " + name}, {"type", "invalid_request_error"}}}}
                    .dump(),
                "application/json");
            return;
        }
        nlohmann::json out;
        out["id"] = name;
        out["object"] = "model";
        out["deleted"] = true;
        res.set_content(out.dump(), "application/json");
    });

#ifdef SERIUS_EXPERIMENTAL_RAG
    // ---------------- RAG endpoints (experimental) ----------------
    // All handlers share rag_mutex_: retrieval mutates nothing but the
    // injected embedder may not be thread-safe, and index writes must not
    // interleave with reads.

    // Ingest a document: POST /v1/rag/documents {"id"?, "text", "metadata"?}
    server_.Post("/v1/rag/documents", [this](const httplib::Request &req, httplib::Response &res) {
        if (!rag_) {
            res.status = 503;
            res.set_content(
                nlohmann::json{
                    {"error", {{"message", "RAG is not enabled on this server"}, {"type", "rag_unavailable"}}}}
                    .dump(),
                "application/json");
            return;
        }
        nlohmann::json body;
        try {
            body = nlohmann::json::parse(req.body.empty() ? "{}" : req.body);
        }
        catch (const std::exception &) {
            res.status = 400;
            res.set_content("{\"error\":{\"message\":\"Invalid JSON\"}}", "application/json");
            return;
        }
        bool types_ok = true;
        const std::string id = field_or(body, "id", std::string(), types_ok);
        const std::string text = field_or(body, "text", std::string(), types_ok);
        const auto meta = field_or(body, "metadata", nlohmann::json::object(), types_ok);
        if (!types_ok || text.empty()) {
            res.status = 400;
            res.set_content("{\"error\":{\"message\":\"'text' is required\"}}", "application/json");
            return;
        }
        std::string doc_id = id;
        if (doc_id.empty()) {
            doc_id = "doc_" + std::to_string(std::hash<std::string>{}(text.substr(0, 256)));
        }
        size_t chunks = 0;
        {
            std::lock_guard<std::mutex> rlk(rag_mutex_);
            chunks = rag_->ingest_document(doc_id, text, meta);
            if (!config_.rag_index_path.empty()) {
                rag_->save_index(config_.rag_index_path);
            }
        }
        nlohmann::json out;
        out["id"] = doc_id;
        out["chunks"] = chunks;
        res.set_content(out.dump(), "application/json");
    });

    // List indexed documents: GET /v1/rag/documents
    server_.Get("/v1/rag/documents", [this](const httplib::Request &, httplib::Response &res) {
        if (!rag_) {
            res.status = 503;
            res.set_content(
                nlohmann::json{
                    {"error", {{"message", "RAG is not enabled on this server"}, {"type", "rag_unavailable"}}}}
                    .dump(),
                "application/json");
            return;
        }
        std::map<std::string, int> docs;
        size_t total_chunks = 0;
        {
            std::lock_guard<std::mutex> rlk(rag_mutex_);
            const auto ids = rag_->document_ids();
            total_chunks = ids.size();
            for (const auto &cid : ids) {
                const size_t hash = cid.rfind('#');
                docs[hash == std::string::npos ? cid : cid.substr(0, hash)]++;
            }
        }
        nlohmann::json out;
        out["object"] = "list";
        out["total_chunks"] = total_chunks;
        out["documents"] = nlohmann::json::array();
        for (const auto &kv : docs) {
            out["documents"].push_back({{"id", kv.first}, {"chunks", kv.second}});
        }
        res.set_content(out.dump(), "application/json");
    });

    // Remove a document and its chunks: DELETE /v1/rag/documents/{id}
    server_.Delete(R"(/v1/rag/documents/([^/]+))", [this](const httplib::Request &req, httplib::Response &res) {
        if (!rag_) {
            res.status = 503;
            res.set_content(
                nlohmann::json{
                    {"error", {{"message", "RAG is not enabled on this server"}, {"type", "rag_unavailable"}}}}
                    .dump(),
                "application/json");
            return;
        }
        const std::string id = req.matches[1].str();
        size_t removed_chunks = 0;
        {
            std::lock_guard<std::mutex> rlk(rag_mutex_);
            const size_t before = rag_->document_ids().size();
            rag_->remove_document(id);
            const size_t after = rag_->document_ids().size();
            removed_chunks = before > after ? (before - after) : 0;
            if (!config_.rag_index_path.empty()) {
                rag_->save_index(config_.rag_index_path);
            }
        }
        res.set_content(nlohmann::json{{"removed", id}, {"chunks_removed", removed_chunks}}.dump(), "application/json");
    });

    // Search: POST /v1/rag/query {"query", "top_k"?}
    server_.Post("/v1/rag/query", [this](const httplib::Request &req, httplib::Response &res) {
        if (!rag_) {
            res.status = 503;
            res.set_content(
                nlohmann::json{
                    {"error", {{"message", "RAG is not enabled on this server"}, {"type", "rag_unavailable"}}}}
                    .dump(),
                "application/json");
            return;
        }
        nlohmann::json body;
        try {
            body = nlohmann::json::parse(req.body.empty() ? "{}" : req.body);
        }
        catch (const std::exception &) {
            res.status = 400;
            res.set_content("{\"error\":{\"message\":\"Invalid JSON\"}}", "application/json");
            return;
        }
        bool types_ok = true;
        const std::string query = field_or(body, "query", std::string(), types_ok);
        const int top_k = field_or(body, "top_k", 0, types_ok);
        if (!types_ok || query.empty() || top_k < 0) {
            res.status = 400;
            res.set_content("{\"error\":{\"message\":\"'query' is required and 'top_k' must be >= 0\"}}",
                            "application/json");
            return;
        }
        std::vector<rag::SearchResult> results;
        {
            std::lock_guard<std::mutex> rlk(rag_mutex_);
            results = rag_->query(query, top_k);
        }
        nlohmann::json out;
        out["object"] = "list";
        out["query"] = query;
        out["data"] = nlohmann::json::array();
        for (const auto &r : results) {
            nlohmann::json item;
            item["id"] = r.id;
            item["text"] = r.text;
            item["score"] = r.score;
            item["metadata"] = r.metadata;
            out["data"].push_back(std::move(item));
        }
        res.set_content(out.dump(), "application/json");
    });

    // Clear the whole index: POST /v1/rag/clear
    server_.Post("/v1/rag/clear", [this](const httplib::Request &, httplib::Response &res) {
        if (!rag_) {
            res.status = 503;
            res.set_content(
                nlohmann::json{
                    {"error", {{"message", "RAG is not enabled on this server"}, {"type", "rag_unavailable"}}}}
                    .dump(),
                "application/json");
            return;
        }
        {
            std::lock_guard<std::mutex> rlk(rag_mutex_);
            rag_->clear();
            if (!config_.rag_index_path.empty()) {
                rag_->save_index(config_.rag_index_path);
            }
        }
        res.set_content("{\"cleared\":true}", "application/json");
    });
#endif  // SERIUS_EXPERIMENTAL_RAG

    server_.Post("/v1/chat/completions", [this](const httplib::Request &req, httplib::Response &res) {
        nlohmann::json body;
        try {
            body = nlohmann::json::parse(req.body.empty() ? "{}" : req.body);
        }
        catch (const std::exception &) {
            res.status = 400;
            res.set_content(openai_error_json("Invalid JSON", "invalid_request_error").dump(), "application/json");
            return;
        }

        // Require at least one input: a non-empty "prompt" or a "messages"
        // array with at least one usable entry. An empty object would
        // otherwise fall back to the default prompt and burn max_tokens of
        // generation for a meaningless request.
        bool types_ok = true;
        const auto messages_it = body.find("messages");
        if (messages_it != body.end() && !messages_it->is_null() && !messages_it->is_array()) {
            types_ok = false;
        }
        const auto messages = field_or(body, "messages", nlohmann::json::array(), types_ok);
        const bool has_messages = messages.is_array() && !messages.empty();
        const std::string prompt_field = field_or(body, "prompt", std::string(), types_ok);
        std::string requested_model = field_or(body, "model", model_name(), types_ok);
        const float temp = field_or(body, "temperature", config_.default_temperature, types_ok);
        const int top_k = field_or(body, "top_k", config_.default_top_k, types_ok);
        const float top_p = field_or(body, "top_p", config_.default_top_p, types_ok);
        const size_t max_new_raw =
            field_or(body, "max_tokens", field_or(body, "max_new_tokens", config_.max_new_tokens, types_ok), types_ok);
        const bool stream = field_or(body, "stream", false, types_ok);
        const uint64_t seed_field = field_or(body, "seed", 0ULL, types_ok);
        const std::vector<std::string> stop = parse_stop_field(body, types_ok);
        const int n_choices = field_or(body, "n", 1, types_ok);
        const float frequency_penalty = field_or(body, "frequency_penalty", 0.0f, types_ok);
        const float presence_penalty = field_or(body, "presence_penalty", 0.0f, types_ok);
        const bool want_logprobs = field_or(body, "logprobs", false, types_ok);
        const int top_logprobs_raw = field_or(body, "top_logprobs", 0, types_ok);
        const int64_t timeout_ms_raw = field_or(body, "timeout_ms", int64_t{0}, types_ok);
        if (timeout_ms_raw < 0) {
            types_ok = false;
        }
        bool include_usage = false;
        if (const auto so = body.find("stream_options"); so != body.end() && so->is_object()) {
            include_usage = field_or(*so, "include_usage", false, types_ok);
        }
        if (!types_ok) {
            res.status = 400;
            res.set_content(openai_error_json("request fields have wrong JSON types", "invalid_request_error").dump(),
                            "application/json");
            return;
        }
        // "user" is accepted for OpenAI parity (end-user id used upstream
        // for abuse monitoring); it must be a string when present.
        const auto user_it = body.find("user");
        if (user_it != body.end() && !user_it->is_null() && !user_it->is_string()) {
            res.status = 400;
            res.set_content(openai_error_json("'user' must be a string", "invalid_request_error", "user").dump(),
                            "application/json");
            return;
        }
        if (n_choices < 1 || n_choices > kMaxChoices) {
            res.status = 400;
            res.set_content(openai_error_json("n must be in [1, 16]", "invalid_request_error", "n").dump(),
                            "application/json");
            return;
        }
        size_t max_new_capped = max_new_raw;
        if (max_new_capped > kMaxNewTokens) {
            max_new_capped = kMaxNewTokens;
        }

        if (!has_messages && prompt_field.empty()) {
            res.status = 400;
            res.set_content(
                openai_error_json("messages or prompt is required", "invalid_request_error", "messages").dump(),
                "application/json");
            return;
        }
        if (requested_model.empty()) {
            requested_model = model_name();
        }

        // Resolve the model up front: its tokenizer decides the prompt
        // format (ChatML vs plain transcript); unknown names get a 404.
        // An empty registry with the default name keeps the old
        // fallback-response behavior.
        bool model_available = false;
        bool is_chatml = false;
        {
            std::lock_guard<std::mutex> lock(inference_mutex_);
            if (LoadedModel *lm = find_model(requested_model)) {
                model_available = true;
                if (lm->tokenizer) {
                    is_chatml = lm->tokenizer->get_id("<|im_start|>") != BPETokenizer::UNK_ID;
                }
            } else if (models_.empty() && requested_model == model_name_) {
                model_available = true;
            }
        }
        if (!model_available) {
            res.status = 404;
            res.set_content(
                openai_error_json("model not found: " + requested_model, "invalid_request_error", "model").dump(),
                "application/json");
            return;
        }

        // Guardrails: reject requests whose user-supplied text matches a
        // blocklisted phrase. Checked on the raw message contents (not the
        // rendered prompt) so ChatML markers can't mask a trigger.
        if (config_.enable_guardrails) {
            std::string user_text = prompt_field;
            if (messages.is_array()) {
                for (const auto &m : messages) {
                    if (!m.is_object()) {
                        continue;
                    }
                    const auto c = m.value("content", nlohmann::json());
                    if (c.is_string()) {
                        user_text += '\n';
                        user_text += c.get<std::string>();
                    }
                }
            }
            if (!guardrails_.check_response(user_text)) {
                res.status = 400;
                res.set_content(openai_error_json("request blocked by guardrails", "content_filter").dump(),
                                "application/json");
                return;
            }
        }

        if (!std::isfinite(temp) || !std::isfinite(top_p)) {
            res.status = 400;
            res.set_content(
                openai_error_json("temperature/top_p must be finite", "invalid_request_error", "temperature").dump(),
                "application/json");
            return;
        }
        if (frequency_penalty < -2.0f || frequency_penalty > 2.0f || presence_penalty < -2.0f ||
            presence_penalty > 2.0f) {
            res.status = 400;
            res.set_content(openai_error_json("frequency_penalty/presence_penalty must be in [-2, 2]",
                                              "invalid_request_error", "frequency_penalty")
                                .dump(),
                            "application/json");
            return;
        }
        if (top_logprobs_raw < 0 || top_logprobs_raw > 20 || (top_logprobs_raw > 0 && !want_logprobs)) {
            res.status = 400;
            res.set_content(openai_error_json("top_logprobs must be in [0, 20] and requires logprobs:true",
                                              "invalid_request_error", "top_logprobs")
                                .dump(),
                            "application/json");
            return;
        }
        const int top_logprobs = want_logprobs ? top_logprobs_raw : -1;
        ResponseFormat response_format;
        {
            std::string rf_err;
            if (!parse_response_format(body, response_format, rf_err)) {
                res.status = 400;
                res.set_content(openai_error_json(rf_err, "invalid_request_error", "response_format").dump(),
                                "application/json");
                return;
            }
        }
#ifdef SERIUS_EXPERIMENTAL_RAG
        // Optional retrieval augmentation: "rag": true, or
        // "rag": {"enabled": true, "top_k": N}. Retrieved chunks are injected
        // as a leading system message (or prepended to a bare "prompt").
        {
            bool rag_on = false;
            int rag_top_k = 0;
            bool rag_bad = false;
            if (const auto it = body.find("rag"); it != body.end() && !it->is_null()) {
                if (it->is_boolean()) {
                    rag_on = it->get<bool>();
                } else if (it->is_number_integer()) {
                    rag_on = it->get<int>() != 0;
                } else if (it->is_object()) {
                    bool ok = true;
                    rag_on = field_or(*it, "enabled", true, ok);
                    rag_top_k = field_or(*it, "top_k", 0, ok);
                    if (!ok || rag_top_k < 0) rag_bad = true;
                } else {
                    rag_bad = true;
                }
            }
            if (rag_bad) {
                res.status = 400;
                res.set_content(openai_error_json("invalid 'rag' field", "invalid_request_error", "rag").dump(),
                                "application/json");
                return;
            }
            if (rag_ && rag_on) {
                std::string rag_query = extract_last_user_message(req.body);
                if (rag_query.empty()) {
                    rag_query = prompt_field;
                }
                if (!rag_query.empty()) {
                    std::string ctx;
                    {
                        std::lock_guard<std::mutex> rlk(rag_mutex_);
                        ctx = rag_->context_block(rag_query, rag_top_k);
                    }
                    if (!ctx.empty()) {
                        const std::string sys_content =
                            "Contesto recuperato dai documenti locali (citazioni [n]):\n" + ctx;
                        if (body.contains("messages") && body["messages"].is_array() && !body["messages"].empty()) {
                            body["messages"].insert(
                                body["messages"].begin(),
                                nlohmann::json::object({{"role", "system"}, {"content", sys_content}}));
                        } else {
                            std::string p = field_or(body, "prompt", std::string(), types_ok);
                            body["prompt"] = sys_content + "\n\n" + p;
                        }
                    }
                }
            }
        }
#endif

        const std::string prompt = prompt_with_response_format(body, is_chatml, response_format);
        const size_t max_new = max_new_capped;
        // Reject prompts that exceed the model's context window: without this
        // guard a huge prompt grows the KV cache (and prefill time) without
        // bound. The KV cache itself grows on demand, so this is a UX/DoS
        // guard, not a memory-safety one.
        {
            std::lock_guard<std::mutex> lock(inference_mutex_);
            if (LoadedModel *lm = find_model(requested_model)) {
                if (lm->llama && lm->tokenizer && prompt_exceeds_context(*lm->llama, *lm->tokenizer, prompt, max_new)) {
                    res.status = 400;
                    res.set_content(openai_error_json("prompt + max_tokens exceeds the model context window",
                                                      "invalid_request_error", "max_tokens")
                                        .dump(),
                                    "application/json");
                    return;
                }
            }
        }

        const std::string req_id =
            "chatcmpl-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count());
        const uint64_t timeout_ms = static_cast<uint64_t>(timeout_ms_raw);

        CompletionBatchSpec spec;
        spec.prompt = prompt;
        spec.fallback_prompt = extract_user_prompt(body);
        spec.requested_model = requested_model;
        spec.req_id = req_id;
        spec.max_new = max_new;
        spec.temp = temp;
        spec.top_k = top_k;
        spec.top_p = top_p;
        spec.seed = seed_field;
        spec.stop = stop;
        spec.frequency_penalty = frequency_penalty;
        spec.presence_penalty = presence_penalty;
        spec.top_logprobs = top_logprobs;
        spec.prepend_bos = !is_chatml;
        spec.is_chatml = is_chatml;
        spec.include_usage = include_usage;
        spec.timeout_ms = timeout_ms;
        spec.n_choices = n_choices;
        spec.response_format = response_format;

        if (stream) {
            res.status = 200;
            res.set_header("Cache-Control", "no-cache");
            res.set_header("Connection", "keep-alive");
            res.set_chunked_content_provider("text/event-stream",
                                             [this, spec](size_t offset, httplib::DataSink &sink) -> bool {
                                                 if (offset > 0) {
                                                     sink.done();
                                                     return true;
                                                 }
                                                 stream_completion_batch(spec, sink);
                                                 return true;
                                             });
            return;
        }

        int http_status = 200;
        std::string err_json;
        const auto results = execute_completion_batch(spec, http_status, err_json);
        if (http_status != 200) {
            res.status = http_status;
            res.set_content(err_json, "application/json");
            return;
        }

        const auto created = static_cast<int64_t>(
            std::chrono::duration_cast<std::chrono::seconds>(std::chrono::system_clock::now().time_since_epoch())
                .count());

        nlohmann::json out;
        out["id"] = req_id;
        out["object"] = "chat.completion";
        out["created"] = created;
        out["model"] = requested_model;
        out["choices"] = nlohmann::json::array();
        const size_t prompt_tokens = results.empty() ? 0 : results[0].prompt_tokens;
        size_t total_completion_tokens = 0;
        for (size_t idx = 0; idx < results.size(); ++idx) {
            const auto &gen_res = results[idx];
            total_completion_tokens += gen_res.completion_tokens;
            nlohmann::json choice = {{"index", static_cast<int>(idx)},
                                     {"message", {{"role", "assistant"}, {"content", gen_res.text}}},
                                     {"finish_reason", gen_res.finish_reason}};
            if (top_logprobs >= 0 && !gen_res.logprobs.empty()) {
                nlohmann::json content = nlohmann::json::array();
                for (const auto &e : gen_res.logprobs) {
                    content.push_back(logprob_entry_to_json(e));
                }
                choice["logprobs"] = {{"content", std::move(content)}};
            }
            out["choices"].push_back(std::move(choice));
        }
        out["usage"] = {{"prompt_tokens", prompt_tokens},
                        {"completion_tokens", total_completion_tokens},
                        {"total_tokens", prompt_tokens + total_completion_tokens}};
        res.set_content(out.dump(), "application/json");
    });

    server_.Post("/v1/completions", [this](const httplib::Request &req, httplib::Response &res) {
        nlohmann::json body;
        try {
            body = nlohmann::json::parse(req.body.empty() ? "{}" : req.body);
        }
        catch (const std::exception &) {
            res.status = 400;
            res.set_content(openai_error_json("Invalid JSON", "invalid_request_error").dump(), "application/json");
            return;
        }

        bool types_ok = true;
        std::string prompt = field_or(body, "prompt", std::string(), types_ok);
        const float temp = field_or(body, "temperature", config_.default_temperature, types_ok);
        const int top_k = field_or(body, "top_k", config_.default_top_k, types_ok);
        const float top_p = field_or(body, "top_p", config_.default_top_p, types_ok);
        const size_t max_new_raw =
            field_or(body, "max_tokens", field_or(body, "max_new_tokens", config_.max_new_tokens, types_ok), types_ok);
        const bool stream = field_or(body, "stream", false, types_ok);
        std::string requested_model = field_or(body, "model", model_name(), types_ok);
        const uint64_t seed_field = field_or(body, "seed", 0ULL, types_ok);
        const std::vector<std::string> stop = parse_stop_field(body, types_ok);
        const int n_choices = field_or(body, "n", 1, types_ok);
        const float frequency_penalty = field_or(body, "frequency_penalty", 0.0f, types_ok);
        const float presence_penalty = field_or(body, "presence_penalty", 0.0f, types_ok);
        const bool want_logprobs = field_or(body, "logprobs", false, types_ok);
        const int top_logprobs_raw = field_or(body, "top_logprobs", 0, types_ok);
        const int64_t timeout_ms_raw = field_or(body, "timeout_ms", int64_t{0}, types_ok);
        if (timeout_ms_raw < 0) {
            types_ok = false;
        }
        if (!types_ok) {
            res.status = 400;
            res.set_content(openai_error_json("request fields have wrong JSON types", "invalid_request_error").dump(),
                            "application/json");
            return;
        }
        // "user" is accepted for OpenAI parity (end-user id used upstream
        // for abuse monitoring); it must be a string when present.
        const auto user_it = body.find("user");
        if (user_it != body.end() && !user_it->is_null() && !user_it->is_string()) {
            res.status = 400;
            res.set_content(openai_error_json("'user' must be a string", "invalid_request_error", "user").dump(),
                            "application/json");
            return;
        }
        // Input-side guardrail, same as the chat endpoint: reject prompts
        // matching a blocklisted phrase before any generation.
        if (config_.enable_guardrails && !guardrails_.check_response(prompt)) {
            res.status = 400;
            res.set_content(openai_error_json("request blocked by guardrails", "content_filter").dump(),
                            "application/json");
            return;
        }
        if (n_choices < 1 || n_choices > kMaxChoices) {
            res.status = 400;
            res.set_content(openai_error_json("n must be in [1, 16]", "invalid_request_error", "n").dump(),
                            "application/json");
            return;
        }
        if (!std::isfinite(temp) || !std::isfinite(top_p)) {
            res.status = 400;
            res.set_content(
                openai_error_json("temperature/top_p must be finite", "invalid_request_error", "temperature").dump(),
                "application/json");
            return;
        }
        if (frequency_penalty < -2.0f || frequency_penalty > 2.0f || presence_penalty < -2.0f ||
            presence_penalty > 2.0f) {
            res.status = 400;
            res.set_content(openai_error_json("frequency_penalty/presence_penalty must be in [-2, 2]",
                                              "invalid_request_error", "frequency_penalty")
                                .dump(),
                            "application/json");
            return;
        }
        if (top_logprobs_raw < 0 || top_logprobs_raw > 20 || (top_logprobs_raw > 0 && !want_logprobs)) {
            res.status = 400;
            res.set_content(openai_error_json("top_logprobs must be in [0, 20] and requires logprobs:true",
                                              "invalid_request_error", "top_logprobs")
                                .dump(),
                            "application/json");
            return;
        }
        const int top_logprobs = want_logprobs ? top_logprobs_raw : -1;
        ResponseFormat response_format;
        {
            std::string rf_err;
            if (!parse_response_format(body, response_format, rf_err)) {
                res.status = 400;
                res.set_content(openai_error_json(rf_err, "invalid_request_error", "response_format").dump(),
                                "application/json");
                return;
            }
        }
        if (response_format.kind != ResponseFormat::Kind::None) {
            prompt += "\n\n" + response_format.hint;
        }
        size_t max_new = max_new_raw;
        if (max_new > kMaxNewTokens) {
            max_new = kMaxNewTokens;
        }
        if (requested_model.empty()) {
            requested_model = model_name();
        }
        {
            std::lock_guard<std::mutex> lock(inference_mutex_);
            LoadedModel *lm = find_model(requested_model);
            if (!lm && !(models_.empty() && requested_model == model_name_)) {
                res.status = 404;
                res.set_content(
                    openai_error_json("model not found: " + requested_model, "invalid_request_error", "model").dump(),
                    "application/json");
                return;
            }
            if (lm && lm->llama && lm->tokenizer &&
                prompt_exceeds_context(*lm->llama, *lm->tokenizer, prompt, max_new)) {
                res.status = 400;
                res.set_content(openai_error_json("prompt + max_tokens exceeds the model context window",
                                                  "invalid_request_error", "max_tokens")
                                    .dump(),
                                "application/json");
                return;
            }
        }
        const std::string req_id =
            "cmpl-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count());
        const uint64_t timeout_ms = static_cast<uint64_t>(timeout_ms_raw);

        CompletionBatchSpec spec;
        spec.prompt = prompt;
        spec.fallback_prompt = prompt;
        spec.requested_model = requested_model;
        spec.req_id = req_id;
        spec.max_new = max_new;
        spec.temp = temp;
        spec.top_k = top_k;
        spec.top_p = top_p;
        spec.seed = seed_field;
        spec.stop = stop;
        spec.frequency_penalty = frequency_penalty;
        spec.presence_penalty = presence_penalty;
        spec.top_logprobs = top_logprobs;
        spec.prepend_bos = true;
        spec.is_chatml = false;
        spec.include_usage = false;
        spec.timeout_ms = timeout_ms;
        spec.n_choices = n_choices;
        spec.response_format = response_format;

        if (stream) {
            res.status = 200;
            res.set_header("Cache-Control", "no-cache");
            res.set_header("Connection", "keep-alive");
            res.set_chunked_content_provider("text/event-stream",
                                             [this, spec](size_t offset, httplib::DataSink &sink) -> bool {
                                                 if (offset > 0) {
                                                     sink.done();
                                                     return true;
                                                 }
                                                 stream_completion_batch(spec, sink);
                                                 return true;
                                             });
            return;
        }

        int http_status = 200;
        std::string err_json;
        const auto results = execute_completion_batch(spec, http_status, err_json);
        if (http_status != 200) {
            res.status = http_status;
            res.set_content(err_json, "application/json");
            return;
        }

        const auto created = static_cast<int64_t>(
            std::chrono::duration_cast<std::chrono::seconds>(std::chrono::system_clock::now().time_since_epoch())
                .count());

        nlohmann::json out;
        out["id"] = req_id;
        out["object"] = "text_completion";
        out["created"] = created;
        out["model"] = requested_model;
        out["choices"] = nlohmann::json::array();
        const size_t prompt_tokens = results.empty() ? 0 : results[0].prompt_tokens;
        size_t total_completion_tokens = 0;
        for (size_t idx = 0; idx < results.size(); ++idx) {
            const auto &gen_res = results[idx];
            total_completion_tokens += gen_res.completion_tokens;
            nlohmann::json choice = {
                {"text", gen_res.text}, {"index", static_cast<int>(idx)}, {"finish_reason", gen_res.finish_reason}};
            if (top_logprobs >= 0 && !gen_res.logprobs.empty()) {
                // Legacy completions shape: parallel arrays + per-token top-k.
                nlohmann::json tokens = nlohmann::json::array();
                nlohmann::json token_logprobs = nlohmann::json::array();
                nlohmann::json top_arr = nlohmann::json::array();
                nlohmann::json offsets = nlohmann::json::array();
                size_t off = 0;
                for (const auto &e : gen_res.logprobs) {
                    tokens.push_back(e.token);
                    token_logprobs.push_back(e.logprob);
                    offsets.push_back(static_cast<int64_t>(off));
                    off += e.token.size();
                    nlohmann::json alts = nlohmann::json::array();
                    for (const auto &alt : e.top_logprobs) {
                        alts.push_back({{"token", alt.token}, {"bytes", alt.bytes}, {"logprob", alt.logprob}});
                    }
                    top_arr.push_back(std::move(alts));
                }
                choice["logprobs"] = {{"tokens", std::move(tokens)},
                                      {"token_logprobs", std::move(token_logprobs)},
                                      {"top_logprobs", std::move(top_arr)},
                                      {"text_offset", std::move(offsets)}};
            }
            out["choices"].push_back(std::move(choice));
        }
        out["usage"] = {{"prompt_tokens", prompt_tokens},
                        {"completion_tokens", total_completion_tokens},
                        {"total_tokens", prompt_tokens + total_completion_tokens}};
        res.set_content(out.dump(), "application/json");
    });

    server_.Post("/v1/embeddings", [this](const httplib::Request &req, httplib::Response &res) {
        nlohmann::json body;
        try {
            body = nlohmann::json::parse(req.body.empty() ? "{}" : req.body);
        }
        catch (const std::exception &) {
            res.status = 400;
            res.set_content("{\"error\":{\"message\":\"Invalid JSON\"}}", "application/json");
            return;
        }

        std::vector<std::string> inputs;
        if (body.contains("input")) {
            if (body["input"].is_string()) {
                inputs.push_back(body["input"].get<std::string>());
            } else if (body["input"].is_array()) {
                for (const auto &item : body["input"]) {
                    if (item.is_string()) {
                        inputs.push_back(item.get<std::string>());
                        if (inputs.size() > kMaxEmbeddingInputs) {
                            break;
                        }
                    }
                }
            }
        }
        if (inputs.empty()) {
            inputs.push_back("");
        }
        if (inputs.size() > kMaxEmbeddingInputs) {
            res.status = 400;
            res.set_content("{\"error\":{\"message\":\"too many inputs\"}}", "application/json");
            return;
        }

        bool emb_types_ok = true;
        const std::string emb_model_name = field_or(body, "model", model_name_, emb_types_ok);
        if (!emb_types_ok) {
            res.status = 400;
            res.set_content("{\"error\":{\"message\":\"request fields have wrong JSON types\"}}", "application/json");
            return;
        }
        std::lock_guard<std::mutex> lock(inference_mutex_);
        metrics_->on_request_start();

        LoadedModel *lm = find_model(emb_model_name);
        const bool emb_ok = lm && lm->llama && lm->tokenizer;

        nlohmann::json out;
        out["object"] = "list";
        out["data"] = nlohmann::json::array();
        out["model"] = emb_ok ? lm->name : emb_model_name;

        size_t total_prompt_tokens = 0;

        for (size_t idx = 0; idx < inputs.size(); ++idx) {
            const std::string &inp = inputs[idx];
            std::vector<float> emb_vector;

            if (emb_ok) {
                std::vector<TokenId> ids = lm->tokenizer->encode(inp);
                if (ids.empty()) ids.push_back(lm->tokenizer->bos_id());
                total_prompt_tokens += ids.size();

                size_t hs = lm->llama->config().hidden_size;
                emb_vector.assign(hs, 0.0f);

                core::autograd::Node *embed_node = lm->llama->embed_tokens();
                if (embed_node && embed_node->data.size() > 0) {
                    const auto &weights = embed_node->data;
                    const auto &wshape = weights.shape();
                    // Tensor::at() is Float32-only and does no bounds checking:
                    // item() handles any dtype (GPU-offloaded models store
                    // Float16/BFloat16 embeddings) and compute_offset applies
                    // strides; clamp indices to the real dimensions.
                    const size_t w_rows = wshape.size() >= 1 ? wshape[0] : 0;
                    const size_t w_cols = wshape.size() >= 2 ? wshape[1] : 0;
                    const size_t vocab = lm->llama->config().vocab_size;
                    const size_t cols = std::min(hs, w_cols);
                    for (auto id : ids) {
                        if (w_rows == 0) break;
                        size_t tid = static_cast<size_t>(id) % vocab;
                        tid %= w_rows;
                        for (size_t d = 0; d < cols; ++d) {
                            emb_vector[d] += weights.item(tid, d);
                        }
                    }
                    for (size_t d = 0; d < hs; ++d) {
                        emb_vector[d] /= static_cast<float>(ids.size());
                    }
                }
            } else {
                emb_vector = {0.0f, 0.0f, 0.0f};
            }

            out["data"].push_back({{"object", "embedding"}, {"embedding", emb_vector}, {"index", idx}});
        }

        out["usage"] = {{"prompt_tokens", total_prompt_tokens}, {"total_tokens", total_prompt_tokens}};
        metrics_->on_request_end(0.0f);
        res.set_content(out.dump(), "application/json");
    });
}

void Server::handle_health(const httplib::Request &, httplib::Response &res)
{
    nlohmann::json j;
    j["status"] = "ok";
    j["model_loaded"] = has_model();
    j["model_name"] = model_name();
    j["ram_bytes"] = process_ram_bytes();
    j["vram_bytes"] = process_vram_bytes();
    res.set_content(j.dump(), "application/json");
}

void Server::handle_metrics(const httplib::Request &req, httplib::Response &res)
{
    const std::string accept = req.get_header_value("Accept");
    if (accept.find("application/json") != std::string::npos) {
        const auto now = std::chrono::steady_clock::now();
        const auto uptime_sec = std::chrono::duration<double>(now - g_start_time).count();
        nlohmann::json j;
        j["uptime_seconds"] = uptime_sec;
        j["model_loaded"] = has_model();
        j["requests_total"] = metrics_->requests_total();
        j["tokens_generated_total"] = metrics_->tokens_generated();
        j["active_requests"] = metrics_->active_requests();
        j["scheduler_running_slots"] = metrics_->scheduler_running();
        j["scheduler_waiting_slots"] = metrics_->scheduler_waiting();
        j["requests_cancelled_total"] = metrics_->requests_cancelled();
        j["requests_timed_out_total"] = metrics_->requests_timed_out();
        j["requests_rejected_total"] = metrics_->requests_rejected();
        j["requests_rate_limited_total"] = metrics_->requests_rate_limited();
        res.set_content(j.dump(), "application/json");
    } else {
        res.set_content(metrics_->prometheus_text(), "text/plain; version=0.0.4; charset=utf-8");
    }
}

int Server::run()
{
    setup_routes();

    // Dedicated ops listener: /health and /metrics are lock-free and cheap,
    // but on the main port each connection occupies a httplib pool slot for
    // the whole request — under load they can starve behind generations.
    // health_port gives monitoring its own listener that never queues.
    if (config_.health_port != 0 && config_.health_port != config_.port) {
        ops_server_ = std::make_unique<httplib::Server>();
        ops_server_->Get("/health",
                         [this](const httplib::Request &req, httplib::Response &res) { handle_health(req, res); });
        ops_server_->Get("/metrics",
                         [this](const httplib::Request &req, httplib::Response &res) { handle_metrics(req, res); });
        ops_thread_ = std::thread([this] {
            // Same resilience as the main listener: a fatal accept() error
            // closes the socket, so re-bind and retry until stop().
            while (!stop_requested_.load()) {
                ops_server_->listen(host_.c_str(), static_cast<int>(config_.health_port));
                if (stop_requested_.load()) {
                    break;
                }
                spdlog::warn("Ops listener failed; re-binding in 1s");
                std::this_thread::sleep_for(std::chrono::seconds(1));
            }
        });
        ops_thread_.detach();
        spdlog::info("Ops endpoints (/health, /metrics) also listening on {}:{}", host_, config_.health_port);
    }

    // WebSocket listener for streaming chat (RFC 6455, own TCP socket —
    // httplib has no WS support). Same JSON-in/SSE-out contract as
    // /v1/chat/completions.
    if (config_.ws_port != 0 && config_.ws_port != config_.port && config_.ws_port != config_.health_port) {
        // Not detached: stop() joins it (the accept loop polls stop_requested_
        // every 200 ms, so the join returns promptly).
        ws_thread_ = std::thread([this] { ws_listener_loop(); });
    }

    spdlog::info("Serius server listening on {}:{}", host_, port_);

    // httplib treats any accept() error other than EMFILE/EINTR/EAGAIN as
    // fatal: it closes the listen socket and listen() returns false. Under
    // connection churn (stress ramp, client aborts) that used to kill the
    // whole process silently. Re-bind and retry until stop() is requested;
    // a genuine bind failure at startup still fails fast on the first try.
    if (!server_.bind_to_port(host_.c_str(), static_cast<int>(port_))) {
        spdlog::error("Failed to bind {}:{}", host_, port_);
        return 1;
    }
    while (!stop_requested_.load()) {
        if (server_.listen_after_bind()) {
            return 0;
        }
        if (stop_requested_.load()) {
            return 0;
        }
        spdlog::warn("Listener socket error on {}:{}; re-binding in 1s", host_, port_);
        std::this_thread::sleep_for(std::chrono::seconds(1));
        if (!server_.bind_to_port(host_.c_str(), static_cast<int>(port_))) {
            spdlog::warn("Re-bind of {}:{} failed; retrying", host_, port_);
        }
    }
    return 0;
}

void Server::stop()
{
    stop_requested_.store(true);
    server_.stop();
    if (ops_server_) {
        ops_server_->stop();
    }
    if (ops_thread_.joinable()) {
        ops_thread_.join();
    }
    // Wake the WS accept loop: it polls with a 200 ms timeout, so it exits
    // on its own once stop_requested_ is set — no socket close needed here.
    if (ws_thread_.joinable()) {
        ws_thread_.join();
    }
}

std::string extract_last_user_message(const std::string &json_body)
{
    try {
        auto body = nlohmann::json::parse(json_body.empty() ? "{}" : json_body);
        return extract_user_prompt(body);
    }
    catch (...) {
        return "";
    }
}

std::string build_completion_text(const std::string &prompt)
{
    return prompt.empty() ? "Serius API is running." : prompt;
}

}  // namespace server
}  // namespace serius
