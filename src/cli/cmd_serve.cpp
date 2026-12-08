#include "cli/cmd_serve.h"

#include <algorithm>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <memory>
#include <string>

#include "../common/defaults.h"
#include "../hub/downloader.h"
#include "../hub/search_engine.h"
#include "../server/server.h"
#include "cli/args_parser.h"
#include "cli/download_progress.h"

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <winsock2.h>
#include <ws2tcpip.h>
#include <windows.h>
#elif defined(__APPLE__)
#include <arpa/inet.h>
#include <mach-o/dyld.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>
#else
#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>
#endif

namespace serius {
namespace cli {

namespace {

/// Directory containing the running executable (empty on failure).
std::filesystem::path executable_dir()
{
#if defined(_WIN32)
    char buf[MAX_PATH];
    const DWORD n = GetModuleFileNameA(nullptr, buf, MAX_PATH);
    if (n == 0 || n >= MAX_PATH) {
        return {};
    }
    return std::filesystem::path(buf).parent_path();
#elif defined(__APPLE__)
    char buf[1024];
    uint32_t size = sizeof(buf);
    if (_NSGetExecutablePath(buf, &size) != 0) {
        return {};
    }
    return std::filesystem::weakly_canonical(std::filesystem::path(buf)).parent_path();
#else
    char buf[4096];
    const ssize_t n = readlink("/proc/self/exe", buf, sizeof(buf) - 1);
    if (n <= 0) {
        return {};
    }
    buf[n] = '\0';
    return std::filesystem::path(buf).parent_path();
#endif
}

/// Resolve the web UI directory: explicit --ui wins; otherwise "ui" next to
/// the current directory, falling back to "ui" next to the executable so
/// packaged installs (binary + ui/ side by side) work from any CWD.
std::string resolve_ui_dir(const std::string &requested)
{
    if (!requested.empty()) {
        return requested;
    }
    const std::filesystem::path cwd_ui = std::filesystem::current_path() / "ui";
    if (std::filesystem::exists(cwd_ui / "index.html")) {
        return "ui";
    }
    const std::filesystem::path exe_ui = executable_dir() / "ui";
    if (std::filesystem::exists(exe_ui / "index.html")) {
        return exe_ui.string();
    }
    return "ui";
}

/// True when nothing is accepting TCP connections on 127.0.0.1:port.
/// A connect() probe is used instead of bind(): on Windows a second bind to
/// a specific address can succeed even while a wildcard listener holds the
/// port, so bind-based checks produce false "free" results.
/// Pre-flight check so `serve` fails fast on a busy port instead of
/// loading a multi-GB model only to fail at bind time.
bool port_bindable(uint16_t port)
{
#ifdef _WIN32
    WSADATA wsa{};
    if (WSAStartup(MAKEWORD(2, 2), &wsa) != 0) {
        return false;
    }
#endif
    // INVALID_SOCKET is ~0u, which static_cast<int> maps to -1 on both
    // Windows (LLP64) and POSIX.
    const int fd = static_cast<int>(::socket(AF_INET, SOCK_STREAM, 0));
    if (fd < 0) {
#ifdef _WIN32
        WSACleanup();
#endif
        return false;
    }
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    addr.sin_port = htons(port);
    // Loopback connect is immediate: refused when free, established when a
    // server is listening.
    const bool in_use = ::connect(fd, reinterpret_cast<sockaddr *>(&addr), sizeof(addr)) == 0;
#ifdef _WIN32
    closesocket(static_cast<SOCKET>(fd));
    WSACleanup();
#else
    ::close(fd);
#endif
    return !in_use;
}

}  // namespace

int cmd_serve(int argc, char **argv)
{
    ArgsParser parser("serius serve", "Start HTTP API server");

    parser.add_flag({"model", "m", "Path to model dir/config/GGUF, or hf://repo_id", true, ""});
    parser.add_flag({"quant", "", "GGUF quant tag for hf:// models (e.g. q4_k_m); default: auto", true, ""});
    parser.add_flag({"type", "", "Model type: 'llama' or 'transformer'", true, "llama"});
    parser.add_flag({"name", "", "Model name reported by /v1/models", true, ""});
    parser.add_flag({"port", "p", "Server port", true, std::to_string(defaults::kHttpPort)});
    parser.add_flag({"host", "", "Server host", true, "0.0.0.0"});
    parser.add_flag({"max-tokens", "", "Default max tokens per request", true, "256"});
    parser.add_flag({"temperature", "", "Default sampling temperature", true, "0.7"});
    parser.add_flag({"top-k", "", "Default top-k sampling (0 = disabled)", true, "40"});
    parser.add_flag({"top-p", "", "Default top-p (nucleus) sampling", true, "0.9"});
    parser.add_flag({"gpu", "", "GPU backend (auto/cpu/cuda)", true, "auto"});
    parser.add_flag({"gpu-layers",
                     "",
                     "Partial GPU offload: layers on GPU, rest CPU (auto/-1 = fit-based, 0 = off, N = force)",
                     true,
                     "-1"});
    parser.add_flag({"ui", "", "Web UI directory (default 'ui')", true, ""});
    parser.add_flag({"health-port", "", "Dedicated port for /health and /metrics (0 = disabled)", true, "0"});
    parser.add_flag({"guardrails", "", "Enable phrase-based input/output guardrails", false, ""});
    parser.add_flag({"guardrail-phrases", "", "Comma-separated phrases that trigger guardrails", true, ""});
    parser.add_flag({"ws-port", "", "WebSocket port for streaming chat (0 = disabled)", true, "0"});
    parser.add_flag({"max-batch",
                     "",
                     "Continuous batching: max concurrent generations per model (1 = off; "
                     "single-slot decode keeps the CUDA graph, multi-slot uses fused "
                     "Mx1 kernels when eligible, eager per-slot otherwise)",
                     true,
                     "1"});
    parser.add_flag({"max-waiting", "", "Continuous batching: max queued waiting requests per model", true, "64"});
    parser.add_flag({"slot-timeout", "", "Per-request generation timeout in ms for batched mode (0 = off)", true, "0"});
    parser.add_flag({"api-key", "", "Comma-separated API keys protecting /v1/* and WS (or SERIUS_API_KEY env)", true, ""});
    parser.add_flag({"rate-limit-rps", "", "Max requests/sec per client on /v1/* (0 = disabled)", true, "0"});
    parser.add_flag({"rate-limit-burst", "", "Burst tokens for rate limiter (0 = ceil(rps))", true, "0"});
    parser.add_flag({"rag", "", "Enable RAG endpoints + 'rag' field in chat completions", false, ""});
    parser.add_flag({"rag-index", "", "RAG index file path", true, "serius_rag.index"});
    parser.add_flag({"rag-embed-model", "", "Embedding model (GGUF/safetensors) for RAG retrieval", true, ""});
    parser.add_flag({"rag-top-k", "", "Default RAG top-k", true, "5"});
    parser.add_flag({"rag-threshold", "", "RAG min vector similarity", true, "0.5"});
    parser.add_flag({"rag-chunk-size", "", "RAG chunk size in chars", true, "1200"});
    parser.add_flag({"rag-chunk-overlap", "", "RAG chunk overlap in chars", true, "150"});
    parser.add_flag({"rag-no-hybrid", "", "Disable BM25+vector hybrid RAG search", false, ""});

    if (!parser.parse(argc, argv)) {
        std::cerr << "Error: " << parser.error() << "\n";
        parser.print_help();
        return 1;
    }

    if (parser.has("help")) {
        parser.print_help();
        return 0;
    }

    std::string model_path = parser.get("model");
    // Convenience: `serius serve model.gguf` works like `--model model.gguf`.
    // Without this the positional was silently ignored and the server started
    // with no model (fallback echo responses).
    if (model_path.empty() && !parser.positionals().empty()) {
        model_path = parser.positionals().front();
    }
    std::string model_type = parser.get("type", "llama");
    const std::string gpu = parser.get("gpu", "auto");

    // Qwen2-family models run through the LLaMA path (arch details come
    // from config/metadata, not the flag).
    if (model_type == "qwen") {
        model_type = "llama";
    }

    // hf://repo_id → resolve the best GGUF on HuggingFace Hub and download it
    // to models/<repo>/ when missing.
    if (model_path.rfind("hf://", 0) == 0) {
        const std::string repo_id = model_path.substr(5);
        const std::string quant_want = parser.get("quant");

        hub::ModelDownloader dl;
        std::cout << "[Serius] Resolving hf://" << repo_id << " ...\n";
        std::string chosen, local;
        const bool resolved = dl.resolve_hf_gguf(repo_id, quant_want, local, chosen, "", make_download_progress());
        finish_download_progress();
        if (!resolved) {
            if (!quant_want.empty()) {
                std::cerr << "[Serius] No GGUF matching --quant=" << quant_want << " in hf://" << repo_id << ".\n";
            } else {
                std::cerr << "[Serius] No .gguf files in hf://" << repo_id
                          << " — use a '-GGUF' repo, or 'serius import' for safetensors.\n";
            }
            return 1;
        }
        model_path = local;
        std::cout << "[Serius] Model: " << model_path << "\n";
    }

    if (!model_path.empty() && !std::filesystem::exists(model_path)) {
        std::cerr << "Error: model path does not exist: " << model_path << "\n";
        return 1;
    }

    server::ServerConfig config;
    config.port = static_cast<uint16_t>(parser.get_int("port", defaults::kHttpPort));
    config.host = parser.get("host", "0.0.0.0");
    config.model_path = model_path;
    config.model_type = model_type;
    const std::string name = parser.get("name");
    if (!name.empty()) {
        config.model_name = name;
    }
    config.max_new_tokens =
        static_cast<size_t>(parser.get_int("max-tokens", static_cast<int>(defaults::kMaxNewTokens)));
    config.default_temperature = parser.get_float("temperature", defaults::kTemperature);
    config.default_top_k = parser.get_int("top-k", defaults::kTopK);
    config.default_top_p = parser.get_float("top-p", defaults::kTopP);
    config.ui_dir = resolve_ui_dir(parser.get("ui"));
    config.health_port = static_cast<uint16_t>(parser.get_int("health-port", 0));
    config.ws_port = static_cast<uint16_t>(parser.get_int("ws-port", 0));
    config.max_batch = static_cast<size_t>(parser.get_int("max-batch", 1));
    config.max_waiting = static_cast<size_t>(std::max(1, parser.get_int("max-waiting", 64)));
    config.slot_timeout_ms = static_cast<uint64_t>(std::max(0, parser.get_int("slot-timeout", 0)));
    {
        const std::string keys = parser.get("api-key");
        size_t pos = 0;
        while (pos <= keys.size()) {
            const size_t comma = keys.find(',', pos);
            std::string k = keys.substr(pos, comma == std::string::npos ? std::string::npos : comma - pos);
            while (!k.empty() && (k.front() == ' ' || k.front() == '\t')) k.erase(k.begin());
            while (!k.empty() && (k.back() == ' ' || k.back() == '\t')) k.pop_back();
            if (!k.empty()) config.api_keys.push_back(std::move(k));
            if (comma == std::string::npos) break;
            pos = comma + 1;
        }
    }
    config.rate_limit_rps = static_cast<double>(std::max(0.0f, parser.get_float("rate-limit-rps", 0.0f)));
    config.rate_limit_burst = static_cast<size_t>(std::max(0, parser.get_int("rate-limit-burst", 0)));
    config.enable_guardrails = parser.has("guardrails");
    {
        const std::string phrases = parser.get("guardrail-phrases");
        size_t pos = 0;
        while (pos <= phrases.size()) {
            const size_t comma = phrases.find(',', pos);
            const std::string phrase = phrases.substr(pos, comma == std::string::npos ? std::string::npos
                                                                                      : comma - pos);
            if (!phrase.empty()) {
                config.guardrail_phrases.push_back(phrase);
            }
            if (comma == std::string::npos) {
                break;
            }
            pos = comma + 1;
        }
    }
    if (config.enable_guardrails) {
        std::cout << "[Serius] Guardrails enabled (" << config.guardrail_phrases.size() << " phrases)\n";
    }
    if (gpu == "cpu") {
        config.gpu_mode = server::ServerConfig::GpuMode::kCpu;
        std::cout << "[Serius] CPU inference (--gpu cpu)\n";
    } else if (gpu == "cuda") {
        config.gpu_mode = server::ServerConfig::GpuMode::kCuda;
        std::cout << "[Serius] GPU inference forced (--gpu cuda)\n";
    }
    // --gpu-layers: "auto"/"-1" = fit-based prefix when the full model
    // doesn't fit, "0" = never partial, N > 0 = force N layers.
    {
        const std::string gl = parser.get("gpu-layers");
        config.gpu_layers = (gl.empty() || gl == "auto") ? -1 : std::atoi(gl.c_str());
    }
    if (config.gpu_layers > 0) {
        std::cout << "[Serius] Partial GPU offload: " << config.gpu_layers << " layers on GPU (--gpu-layers)\n";
    }

#ifdef SERIUS_EXPERIMENTAL_RAG
    // RAG: enabled explicitly via --rag, or implicitly when rag options are
    // given. The embedding model (optional) is probed once to learn its dim.
    // rag_embed_mgr must outlive server.run() below — declared at function
    // scope for that reason.
    std::unique_ptr<hub::EmbeddingManager> rag_embed_mgr;
    const std::string rag_embed_model = parser.get("rag-embed-model");
    if (parser.has("rag") || parser.has("rag-index") || !rag_embed_model.empty()) {
        config.rag_enabled = true;
        config.rag_index_path = parser.get("rag-index", "serius_rag.index");
        config.rag_top_k = parser.get_int("rag-top-k", 5);
        config.rag_threshold = parser.get_float("rag-threshold", 0.5f);
        config.rag_chunk_size = static_cast<size_t>(parser.get_int("rag-chunk-size", 1200));
        config.rag_chunk_overlap = static_cast<size_t>(parser.get_int("rag-chunk-overlap", 150));
        config.rag_hybrid = !parser.has("rag-no-hybrid");

        if (!rag_embed_model.empty()) {
            rag_embed_mgr = std::make_unique<hub::EmbeddingManager>();
            rag_embed_mgr->load_model(rag_embed_model);
            if (rag_embed_mgr->is_model_loaded()) {
                auto probe = rag_embed_mgr->compute_document_embedding("probe");
                if (!probe.empty()) {
                    config.rag_embedding_dim = probe.size();
                }
                config.rag_doc_embed_fn = rag_embed_mgr->document_embed_fn();
                config.rag_query_embed_fn = rag_embed_mgr->query_embed_fn();
                std::cout << "[Serius] RAG embedder: " << rag_embed_model
                          << " (dim=" << config.rag_embedding_dim << ")\n";
            } else {
                std::cerr << "[Serius] Warning: RAG embed model not loaded; hash fallback\n";
            }
        }
        std::cout << "[Serius] RAG enabled (index: " << config.rag_index_path << ")\n";
    }
#else
    if (parser.has("rag") || parser.has("rag-index") || parser.has("rag-embed-model")) {
        std::cerr << "[Serius] Warning: RAG requires building with -DSERIUS_EXPERIMENTAL_RAG=ON\n";
    }
#endif

    std::cout << "[Serius] Starting server on " << config.host << ":" << config.port;
    if (!config.model_path.empty()) {
        std::cout << " (model: " << config.model_path << ", type: " << config.model_type << ")";
    } else {
        std::cout << " (no model loaded — API returns fallback responses)";
    }
    std::cout << "\n";

    if (!port_bindable(config.port)) {
        std::cerr << "[Serius] Error: port " << config.port << " is already in use"
                  << " — stop the existing server or pick another --port\n";
        return 1;
    }

    server::Server server(config);
    return server.run();
}

}  // namespace cli
}  // namespace serius
