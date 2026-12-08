#include "cli/llama_loader.h"

#include <filesystem>
#include <iostream>
#include <memory>
#include <string>

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <psapi.h>
#endif

#include "../distributed/bootstrap.h"
#include "../hub/downloader.h"
#include "cli/download_progress.h"
#include "infer/llama_inference.h"
#include "io/config_loader.h"
#include "io/gguf_loader.h"
#include "io/hf_llama_loader.h"
#include "tokenizer/bpe.h"
#include "transformer/llama_model.h"

namespace serius {
namespace cli {

namespace {

void report_mem_if_requested(const char *tag)
{
#if defined(_WIN32)
    if (getenv("SERIUS_MEMPROF") == nullptr) {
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

}  // namespace

std::unique_ptr<LlamaCliModel> load_llama_cli_model(const std::string &model_path_in, const std::string &gpu_mode,
                                                    const std::string &quant_tag, int gpu_layers)
{
    std::string model_path = model_path_in;

    // hf://repo_id → resolve the best GGUF on HuggingFace Hub, download it to
    // models/<repo>/ if missing, then load the local file like any other path.
    if (model_path.rfind("hf://", 0) == 0) {
        const std::string repo_id = model_path.substr(5);

        hub::ModelDownloader dl;
        std::cout << "[Serius] Resolving hf://" << repo_id << " ...\n";
        std::string chosen, local;
        const bool resolved = dl.resolve_hf_gguf(repo_id, quant_tag, local, chosen, "", make_download_progress());
        finish_download_progress();
        if (!resolved) {
            if (!quant_tag.empty()) {
                std::cerr << "[Serius] No GGUF matching --quant=" << quant_tag << " in hf://" << repo_id << ".\n";
            } else {
                std::cerr << "[Serius] No .gguf files in hf://" << repo_id
                          << " — use a '-GGUF' repo, or 'serius import' for safetensors.\n";
            }
            return nullptr;
        }

        model_path = local;
        std::cout << "[Serius] Model: " << model_path << "\n";
    }

    auto out = std::make_unique<LlamaCliModel>();
    out->resolved_path = model_path;

    // Distributed launch: SERIUS_RANK/WORLD_SIZE/TP_SIZE/PP_SIZE env vars.
    // Single-node env (or no vars) => nullptr context, zero overhead.
    try {
        out->dist = distributed::DistributedContext::bootstrap();
    } catch (const std::exception &e) {
        std::cerr << "[Serius] Distributed bootstrap failed: " << e.what() << "\n";
        return nullptr;
    }
    if (out->dist != nullptr) {
        const auto &env = out->dist->env();
        std::cout << "[Serius] Distributed: rank=" << env.rank << "/" << env.world_size
                  << " tp_size=" << env.tp_size << " pp_size=" << env.pp_size << " backend=" << env.backend << "\n";
    }
    BPETokenizer &tokenizer = out->tokenizer;

    // Load Tokenizer
    std::string model_dir = model_path;
    std::string config_path = model_path;
    if (std::filesystem::is_directory(model_path)) {
        model_dir = model_path;
        config_path = model_path + "/config.json";
    } else {
        size_t pos = model_path.find_last_of("/\\");
        model_dir = (pos != std::string::npos) ? model_path.substr(0, pos) : ".";
    }

    std::string vocab_path = model_dir + "/tokenizer.json";
    if (!std::filesystem::exists(vocab_path)) {
        vocab_path = model_dir + "/vocab.json";
    }
    if (std::filesystem::exists(vocab_path)) {
        tokenizer.load(vocab_path);
        std::cout << "[Serius] Loaded vocab (" << tokenizer.vocab_size() << " tokens) from " << vocab_path << "\n";
    }

    // First .gguf found for this model (file path or inside model_dir) —
    // reused for tokenizer/config extraction and for the packed-only
    // decision that must be known before model construction. Located
    // unconditionally: when tokenizer.json AND config.json both exist the
    // fallback blocks below never run, and gating the search inside them
    // left gguf_candidate empty — silently disabling defer_dense_params
    // and allocating ~4 B/param of dense FP32 projections that the
    // packed-only release only frees AFTER the whole GGUF is loaded
    // (~30 GB transient on 7B-class models).
    std::string gguf_candidate;
    auto find_gguf = [&]() -> std::string {
        if (std::filesystem::is_regular_file(model_path) && model_path.size() >= 5 &&
            model_path.compare(model_path.size() - 5, 5, ".gguf") == 0) {
            return model_path;
        }
        if (std::filesystem::is_directory(model_dir)) {
            for (const auto &entry : std::filesystem::directory_iterator(model_dir)) {
                std::string p = entry.path().string();
                if (p.size() >= 5 && p.compare(p.size() - 5, 5, ".gguf") == 0) {
                    return p;
                }
            }
        }
        return {};
    };
    gguf_candidate = find_gguf();

    // If no vocab was loaded from JSON, look for GGUF tokenizer in model_path or model_dir
    if (tokenizer.vocab_size() <= 260) {
        if (!gguf_candidate.empty()) {
            auto tok_data = io::load_gguf_tokenizer(gguf_candidate);
            if (tok_data.valid) {
                tokenizer.load_from_gguf(tok_data);
                std::cout << "[Serius] Loaded vocab (" << tokenizer.vocab_size() << " tokens) from GGUF "
                          << gguf_candidate << "\n";
            }
        }
    }

    model::LLamaConfig config;
    // config_path may point at a .gguf file itself — only treat it as a
    // JSON config when it actually ends in .json.
    bool has_config_json = config_path.size() >= 5 && config_path.compare(config_path.size() - 5, 5, ".json") == 0 &&
                           std::filesystem::exists(config_path);
    if (has_config_json) {
        config = io::load_llama_config(config_path);
    }

    // If config.json is missing (common with GGUF-only distributions),
    // extract model dimensions directly from the GGUF metadata.
    if (!has_config_json) {
        if (!gguf_candidate.empty()) {
            auto mc = io::gguf_to_model_config(gguf_candidate);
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
                // GGUF has no reliable vocab_size key for all archs; the
                // tokenizer (loaded from the same file) knows the truth.
                if (tokenizer.vocab_size() > 0) {
                    config.vocab_size = tokenizer.vocab_size();
                }
                std::cout << "[Serius] Loaded model config from GGUF metadata (" << gguf_candidate << ")\n";
            }
        }
    }

    // Detect architecture from GGUF metadata so LLaMABlock::forward can branch
    // on Gemma (GeLU non-gated MLP + sliding window) / Mistral (sliding window)
    // / Phi (partial rotary) vs the default LLaMA path.
    if (!gguf_candidate.empty()) {
        const std::string arch = io::gguf_architecture(gguf_candidate);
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
        } else {
            config.architecture = model::ModelArchitecture::kLlama;  // llama, qwen2, qwen2.5, ...
        }
    }

    if (config.vocab_size == 0) {
        config.vocab_size = tokenizer.vocab_size() > 0 ? tokenizer.vocab_size() : 32000;
    }

    std::cout << "[Serius] Initializing LLaMA model (hidden=" << config.hidden_size
              << ", layers=" << config.num_hidden_layers << ", heads=" << config.num_attention_heads
              << ", kv_heads=" << config.num_key_value_heads << ")...\n";

    const distributed::DistributedTopology &topology =
        (out->dist != nullptr) ? out->dist->topology() : distributed::DistributedTopology::single_node();
    // Packed-only GGUF decision (env override or automatic RAM-based — see
    // io::gguf_packed_only_for). Must be known BEFORE construction so the
    // big FP32 projection params can stay unallocated: this is what makes
    // multi-billion-param GGUFs loadable on machines with ~24 GB RAM.
    const bool defer_dense_params = !gguf_candidate.empty() && io::gguf_packed_only_for(gguf_candidate);
    auto model = std::make_unique<model::LLaMAModel>(config, topology, defer_dense_params);
    report_mem_if_requested("model-constructed");

    if (std::filesystem::is_regular_file(model_path) && model_path.size() >= 5 &&
        model_path.compare(model_path.size() - 5, 5, ".gguf") == 0) {
        if (io::load_llama_weights_from_gguf_file(model_path, model.get())) {
            out->weights_loaded = true;
            std::cout << "[Serius] Successfully loaded weights from GGUF file " << model_path << "\n";
        } else {
            std::cout << "[Serius] Warning: Could not load weights from " << model_path << " (using random init)\n";
        }
    } else if (std::filesystem::is_directory(model_dir)) {
        if (io::load_llama_weights_from_dir(model_dir, model.get())) {
            out->weights_loaded = true;
            std::cout << "[Serius] Successfully loaded weights from " << model_dir << "\n";
        } else {
            std::cout << "[Serius] Warning: Could not load weights from " << model_dir << " (using random init)\n";
        }
    }

    // --gpu-layers: partial offload of the first N blocks (llama.cpp
    // --n-gpu-layers style). N >= layer count falls through to full offload.
    // gpu_layers < 0 ("auto", the default) picks the largest prefix that
    // fits free VRAM when the full model doesn't — handled below.
    if (gpu_layers > 0 && gpu_mode != "cpu") {
        const size_t nl = static_cast<size_t>(gpu_layers);
        if (nl >= model->layers().size()) {
            std::cout << "[Serius] --gpu-layers " << gpu_layers
                      << " >= layer count — using full GPU offload decision\n";
        } else if (infer::offload_llama_model_partial(*model, nl)) {
            report_mem_if_requested("partial-offload");
            out->model = std::move(model);
            return out;
        } else {
            std::cerr << "[Serius] Partial GPU offload unavailable (CUDA off or bad range)"
                      << " — staying on CPU\n";
        }
    }

    const auto gpu_mode_enum = (gpu_mode == "cpu")    ? infer::LlamaGpuMode::kCpu
                               : (gpu_mode == "cuda") ? infer::LlamaGpuMode::kCuda
                                                      : infer::LlamaGpuMode::kAuto;
    const auto gpu_dec = infer::resolve_llama_gpu(*model, gpu_mode_enum);

    // --gpu-layers auto: the full model doesn't fit — offload the largest
    // leading-layer prefix that does instead of dropping to CPU. Also
    // covers forced --gpu cuda with insufficient VRAM (partial is still
    // GPU); a failed plan falls through to the normal decision below.
    if (gpu_layers < 0 && gpu_mode != "cpu" && gpu_dec.fit == infer::LlamaGpuFit::kInsufficientVram) {
        const size_t n = infer::plan_partial_gpu_layers(*model);
        const size_t total = model->layers().size();
        if (n > 0 && n < total && infer::offload_llama_model_partial(*model, n)) {
            std::cout << "[Serius] Auto partial GPU offload: " << n << "/" << total
                      << " layers on GPU (full model needs ~" << gpu_dec.need_bytes / 1073741824.0
                      << " GiB vs " << gpu_dec.free_bytes / 1073741824.0 << " GiB free)\n";
            report_mem_if_requested("auto-partial-offload");
            out->model = std::move(model);
            return out;
        }
    }

    if (gpu_dec.use_gpu) {
        if (gpu_dec.fit == infer::LlamaGpuFit::kInsufficientVram) {
            std::cerr << "[Serius] Warning: GPU forced but estimate needs ~" << gpu_dec.need_bytes / 1073741824.0
                      << " GiB vs " << gpu_dec.free_bytes / 1073741824.0 << " GiB free\n";
        }
        try {
            if (infer::offload_llama_model_to_gpu(*model)) {
                std::cout << "[Serius] Model ~" << gpu_dec.est_params / 1e9 << "B params moved to GPU (~"
                          << gpu_dec.need_bytes / 1073741824.0 << " GiB, " << gpu_dec.reason << ")\n";
            }
        }
        catch (const std::exception &e) {
            std::cerr << "[Serius] GPU offload failed: " << e.what() << " — CPU fallback\n";
        }
    } else if (gpu_dec.fit == infer::LlamaGpuFit::kInsufficientVram) {
        std::cerr << "[Serius] Model ~" << gpu_dec.est_params / 1e9 << "B params needs ~"
                  << gpu_dec.need_bytes / 1073741824.0 << " GiB VRAM but only " << gpu_dec.free_bytes / 1073741824.0
                  << " GiB free — staying on CPU (" << gpu_dec.reason << ")\n";
    } else if (gpu_mode == "cpu") {
        std::cout << "[Serius] CPU inference (--gpu cpu)\n";
    }

    report_mem_if_requested("post-offload");
    out->model = std::move(model);
    return out;
}

}  // namespace cli
}  // namespace serius
