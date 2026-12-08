#pragma once

#include <httplib.h>

#include <atomic>
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "../common/defaults.h"
#include "../safety/guardrails.h"
#include "../tokenizer/bpe.h"
#include "rate_limiter.h"

namespace serius {
namespace model {
class LLaMAModel;
class QwenModel;
class TransformerModel;
}  // namespace model
namespace infer {
struct KVCache;
}
class BPETokenizer;
namespace rag {
class RAGRetriever;
}

namespace server {

class InferenceMetrics;
class LlamaGenScheduler;
struct CompletionBatchSpec;
struct GenerationResult;

struct ServerConfig
{
    uint16_t port = defaults::kHttpPort;
    std::string host = defaults::kHost;
    std::string model_path = "";
    std::string model_type = "llama";  // "llama", "qwen", "transformer"
    std::string model_name = "default";
    size_t max_new_tokens = defaults::kMaxNewTokens;
    float default_temperature = defaults::kTemperature;
    int default_top_k = defaults::kTopK;
    float default_top_p = defaults::kTopP;
    std::string ui_dir = "ui";  // Directory for web UI static files
    /// Optional dedicated port for /health and /metrics only. On the main
    /// port these cheap handlers queue behind generation jobs in httplib's
    /// FIFO thread pool and can starve under load; a separate listener keeps
    /// monitoring responsive. 0 = disabled (endpoints only on `port`).
    uint16_t health_port = 0;
    /// GPU backend for the loaded LLaMA model: auto = plan from model size vs
    /// free VRAM, cpu = never offload, cuda = require GPU (warn if it can't fit).
    enum class GpuMode { kAuto, kCpu, kCuda } gpu_mode = GpuMode::kAuto;
    /// Partial GPU offload (--gpu-layers): < 0 (default) = auto — largest
    /// leading-layer prefix that fits free VRAM when the full model
    /// doesn't; 0 = never partial; N > 0 = force N leading blocks on GPU,
    /// rest CPU. N >= layer count falls back to the full offload.
    int gpu_layers = -1;
    /// Enable phrase-based guardrails on /v1/chat/completions: user input
    /// matching a phrase is rejected with 400; model output matching a
    /// phrase is replaced with a refusal (non-streaming path only).
    bool enable_guardrails = false;
    /// Case-insensitive substrings that trigger the guardrails.
    std::vector<std::string> guardrail_phrases;
    /// Optional WebSocket listener (RFC 6455) for streaming chat.
    /// Clients send one JSON request per text message (same fields as
    /// /v1/chat/completions) and receive SSE payloads as WS text messages.
    /// 0 = disabled.
    uint16_t ws_port = 0;
    /// Continuous batching (--max-batch N): up to N concurrent generation
    /// slots per LLaMA model, decoded together through llama_decode_batch.
    /// 1 = legacy serialized path (default, zero behavior change).
    size_t max_batch = 1;
    /// Maximum queued waiting requests per model before returning 503.
    size_t max_waiting = 64;
    /// Default per-slot generation timeout in milliseconds (0 = unlimited).
    uint64_t slot_timeout_ms = 0;

    /// Optional API keys protecting /v1/* HTTP endpoints and WebSocket upgrades
    /// (Bearer token or X-API-Key). Empty = open mode (also reads SERIUS_API_KEY
    /// comma-separated when empty).
    std::vector<std::string> api_keys;
    /// Optional per-client token-bucket rate limit (requests/sec) for /v1/* and WS.
    /// 0 = disabled (also reads SERIUS_RATE_LIMIT_RPS when 0).
    double rate_limit_rps = 0.0;
    /// Max burst tokens for the rate limiter (0 = ceil(rate_limit_rps)).
    size_t rate_limit_burst = 0;

    /// Experimental RAG (requires SERIUS_EXPERIMENTAL_RAG=ON): enables the
    /// /v1/rag/* endpoints and per-request "rag" retrieval in
    /// /v1/chat/completions. The index persists at rag_index_path.
    bool rag_enabled = false;
    std::string rag_index_path = "serius_rag.index";
    /// Embedding dim; must match the injected embedder output (probed by
    /// the CLI when --rag-embed-model is used). Hash fallback otherwise.
    size_t rag_embedding_dim = 768;
    size_t rag_chunk_size = 1200;
    size_t rag_chunk_overlap = 150;
    int rag_top_k = 5;
    float rag_threshold = 0.5f;
    bool rag_hybrid = true;
    /// Embedder hooks injected by the host process (e.g. `serius serve`
    /// wires hub::EmbeddingManager here). Empty = deterministic hash
    /// fallback, which carries no semantic signal.
    std::function<std::vector<float>(const std::string &)> rag_doc_embed_fn;
    std::function<std::vector<float>(const std::string &)> rag_query_embed_fn;
};

/// A model loaded into the server's registry, keyed by name.
/// Holds the weights, tokenizer and (for LLaMA) a dedicated KV cache —
/// the CUDA decode graph is bound to the cache instance, so each model
/// needs its own.
struct LoadedModel
{
    std::string name;
    std::string type;  // "llama" | "transformer" | "qwen"
    int64_t created = 0;
    std::unique_ptr<model::LLaMAModel> llama;
    std::unique_ptr<model::QwenModel> qwen;
    std::unique_ptr<model::TransformerModel> transformer;
    std::unique_ptr<BPETokenizer> tokenizer;
    std::unique_ptr<infer::KVCache> kv_cache;
    /// Token ids currently materialized in kv_cache (prompt + generated),
    /// used for prefix reuse across chat turns. Empty = cache cold.
    std::vector<TokenId> cached_token_ids;
    /// Continuous-batching scheduler (max_batch > 1, llama models only).
    /// When set, ALL generation for this model must go through it — the
    /// scheduler thread owns inference; kv_cache above stays unused.
    std::unique_ptr<LlamaGenScheduler> scheduler;
    LoadedModel() = default;
    LoadedModel(LoadedModel &&) = default;
    LoadedModel &operator=(LoadedModel &&) = default;
    LoadedModel(const LoadedModel &) = delete;
    LoadedModel &operator=(const LoadedModel &) = delete;
    ~LoadedModel();
};

/// HTTP server for inference API (OpenAI-compatible endpoints).
/// Uses cpp-httplib; run() blocks until shutdown.
class Server
{
   public:
    explicit Server(uint16_t port = defaults::kHttpPort);
    explicit Server(const ServerConfig &config);
    ~Server();

    /// Load a model and tokenizer from directory or config file.
    /// `name` overrides the registry key; when empty the name is derived
    /// from the path (file stem or directory name). Re-loading an existing
    /// name fails; use a different name or unload first.
    bool load_model(const std::string &model_dir_or_config, const std::string &type = "llama",
                    const std::string &name = "");

    /// Unload a model by registry name. Returns false if not found.
    /// Blocks until any in-flight inference on that model finishes.
    bool unload_model(const std::string &name);

    /// Direct setters for pre-constructed models (useful for testing or programmatic setup)
    void set_llama_model(std::unique_ptr<model::LLaMAModel> model, std::unique_ptr<BPETokenizer> tokenizer = nullptr);
    void set_transformer_model(std::unique_ptr<model::TransformerModel> model,
                               std::unique_ptr<BPETokenizer> tokenizer = nullptr);

    /// Check if a model is currently loaded
    bool has_model() const;

    /// Get or set model name reported by /v1/models
    void set_model_name(const std::string &name);
    std::string model_name() const;

    /// Start listening; blocks until stop or error.
    /// Returns 0 on normal stop, non-zero on error.
    int run();

    /// Stop the server (thread-safe signal to exit).
    void stop();

    uint16_t port() const { return port_; }
    InferenceMetrics &metrics();

   private:
    void setup_routes();

    /// Shared handlers for /health and /metrics, used by both the main
    /// listener and the optional dedicated ops listener (health_port).
    void handle_health(const httplib::Request &req, httplib::Response &res);
    void handle_metrics(const httplib::Request &req, httplib::Response &res);

    /// WebSocket listener loop (ws_port) and per-connection handler.
    /// Implemented in server_ws.cpp; sockets are plain TCP, not httplib.
    void ws_listener_loop();
    void handle_ws_connection(int client_fd);
    /// client_fd is the raw socket value widened to uintptr_t (SOCKET is
    /// pointer-sized on Win64).
    void handle_ws_request(uintptr_t client_fd, const std::string &body_str, const std::string &rate_key);
    bool check_api_key_value(const std::string &presented) const;

    /// Resolve a requested model name to a registry entry.
    /// Empty/"default-ish" names fall back to model_name_ then the first
    /// loaded model. Caller must hold inference_mutex_.
    LoadedModel *find_model(const std::string &name);

    /// Load a GGUF file into a LoadedModel (no registry insert, no lock).
    LoadedModel load_llama_gguf(const std::string &gguf_path);
    /// Load a LLaMA model from a directory or config.json path.
    LoadedModel load_llama_dir(const std::string &model_dir_or_config);
    /// Load a TransformerModel from a directory or config.json path.
    LoadedModel load_transformer_entry(const std::string &model_dir_or_config);
    /// Pick a unique registry name: explicit > derived > model_name_.
    std::string pick_model_name(const std::string &explicit_name, const std::string &derived);
    /// Offload a LLaMA model to GPU when it fits; logs and stays on CPU
    /// otherwise. No-op for non-LLaMA or when gpu_mode is kCpu.
    void maybe_offload_to_gpu(model::LLaMAModel &model);
    /// Create the continuous-batching scheduler for a freshly loaded
    /// LLaMA model when config_.max_batch > 1.
    void maybe_create_gen_scheduler(LoadedModel &entry);
    std::vector<GenerationResult> execute_completion_batch(const CompletionBatchSpec &spec, int &http_status,
                                                           std::string &err_json);
    void stream_completion_batch(const CompletionBatchSpec &spec, httplib::DataSink &sink);

    uint16_t port_;
    std::string host_;
    ServerConfig config_;
    httplib::Server server_;
    /// Optional dedicated ops listener (health_port): owns its own
    /// httplib::Server so /health//metrics never queue behind inference.
    std::unique_ptr<httplib::Server> ops_server_;
    std::thread ops_thread_;
    /// WebSocket listener state (ws_port): listen fd published for stop(),
    /// accept loop on ws_thread_.
    std::atomic<int> ws_listen_fd_{-1};
    std::thread ws_thread_;
    /// Set by stop(); lets run() distinguish a user-requested shutdown
    /// from a transient listener failure worth retrying.
    std::atomic<bool> stop_requested_{false};

    std::string model_name_ = "default";
    std::string model_type_ = "llama";
    /// Registry of loaded models, keyed by name. model_name_ is the
    /// default/primary name used when a request doesn't specify one.
    std::map<std::string, LoadedModel> models_;
    /// Registry name of the most recent successful load_model() call.
    std::string last_loaded_name_;
    std::unique_ptr<InferenceMetrics> metrics_;
    std::vector<std::string> effective_api_keys_;
    std::unique_ptr<TokenBucketLimiter> rate_limiter_;
#ifdef SERIUS_EXPERIMENTAL_RAG
    /// RAG retriever, created in setup_routes() when config_.rag_enabled.
    /// rag_mutex_ serializes access: the injected embedder may not be
    /// thread-safe and BM25/index mutation must not interleave.
    std::unique_ptr<rag::RAGRetriever> rag_;
    mutable std::mutex rag_mutex_;
#endif
    /// Phrase blocklist applied to chat inputs/outputs when
    /// ServerConfig::enable_guardrails is set.
    safety::Guardrails guardrails_;
    /// Serializes load_model() calls among themselves; the slow weight
    /// loading runs WITHOUT inference_mutex_ so inference keeps serving
    /// other models while a GGUF loads. Only the registry insert takes
    /// inference_mutex_.
    std::mutex load_mutex_;
    mutable std::mutex inference_mutex_;
};

/// Build a small OpenAI-compatible completion payload from the last user prompt.
std::string build_completion_text(const std::string &prompt);

/// Extract the last user message from an OpenAI-like chat JSON payload.
std::string extract_last_user_message(const std::string &json_body);

}  // namespace server
}  // namespace serius
