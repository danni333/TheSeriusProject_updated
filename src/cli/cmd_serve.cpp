#include "cli/cmd_serve.h"

#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <string>

#include "../common/defaults.h"
#include "../hub/downloader.h"
#include "../server/server.h"
#include "cli/args_parser.h"
#include "cli/download_progress.h"

#if defined(_WIN32)
#include <windows.h>
#elif defined(__APPLE__)
#include <mach-o/dyld.h>
#else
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
    parser.add_flag({"gpu-layers", "", "Partial GPU offload: layers on GPU, rest CPU (-1 = auto)", true, "-1"});
    parser.add_flag({"ui", "", "Web UI directory (default 'ui')", true, ""});
    parser.add_flag({"health-port", "", "Dedicated port for /health and /metrics (0 = disabled)", true, "0"});
    parser.add_flag({"guardrails", "", "Enable phrase-based input/output guardrails", false, ""});
    parser.add_flag({"guardrail-phrases", "", "Comma-separated phrases that trigger guardrails", true, ""});
    parser.add_flag({"ws-port", "", "WebSocket port for streaming chat (0 = disabled)", true, "0"});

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
    config.gpu_layers = parser.get_int("gpu-layers", -1);
    if (config.gpu_layers > 0) {
        std::cout << "[Serius] Partial GPU offload: " << config.gpu_layers << " layers on GPU (--gpu-layers)\n";
    }

    std::cout << "[Serius] Starting server on " << config.host << ":" << config.port;
    if (!config.model_path.empty()) {
        std::cout << " (model: " << config.model_path << ", type: " << config.model_type << ")";
    } else {
        std::cout << " (no model loaded — API returns fallback responses)";
    }
    std::cout << "\n";

    server::Server server(config);
    return server.run();
}

}  // namespace cli
}  // namespace serius
