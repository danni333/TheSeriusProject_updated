#include "server/server.h"

#include <gtest/gtest.h>
#include <httplib.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <chrono>
#include <cstring>
#include <thread>
#include <vector>

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <winsock2.h>
#include <ws2tcpip.h>
#pragma comment(lib, "ws2_32.lib")
#else
#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>
#endif

#include "server/metrics.h"
#include "tokenizer/bpe.h"
#include "transformer/llama_model.h"
#include "transformer/model.h"

namespace {

int find_free_port()
{
    httplib::Server port_probe;
    int port = port_probe.bind_to_any_port("127.0.0.1");
    bool probe_result = false;
    std::thread port_probe_thread([&] { probe_result = port_probe.listen_after_bind(); });
    port_probe.wait_until_ready();
    port_probe.stop();
    port_probe_thread.join();
    if (!probe_result) return 0;
    return port;
}

void wait_for_server(httplib::Client &client, int timeout_seconds = 5)
{
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(timeout_seconds);
    while (std::chrono::steady_clock::now() < deadline) {
        auto res = client.Get("/health");
        if (res && res->status == 200) {
            return;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(15));
    }
}

TEST(ServerTest, StopsFromAnotherThread)
{
    int port = find_free_port();
    ASSERT_GT(port, 0);

    serius::server::Server server(static_cast<uint16_t>(port));
    int run_result = -1;
    std::thread server_thread([&] { run_result = server.run(); });

    httplib::Client client("127.0.0.1", port);
    wait_for_server(client);

    auto response = client.Get("/health");
    server.stop();
    server_thread.join();

    ASSERT_TRUE(response);
    EXPECT_EQ(response->status, 200);
    EXPECT_EQ(run_result, 0);
}

TEST(ServerTest, HealthAndPrometheusMetrics)
{
    int port = find_free_port();
    ASSERT_GT(port, 0);

    serius::server::Server server(static_cast<uint16_t>(port));
    std::thread server_thread([&] { server.run(); });

    httplib::Client client("127.0.0.1", port);
    wait_for_server(client);

    auto health_res = client.Get("/health");
    ASSERT_TRUE(health_res);
    EXPECT_EQ(health_res->status, 200);
    auto health_json = nlohmann::json::parse(health_res->body);
    EXPECT_EQ(health_json["status"], "ok");
    EXPECT_FALSE(health_json["model_loaded"].get<bool>());

    auto metrics_res = client.Get("/metrics");
    ASSERT_TRUE(metrics_res);
    EXPECT_EQ(metrics_res->status, 200);
    EXPECT_NE(metrics_res->body.find("llm_requests_total"), std::string::npos);

    server.stop();
    server_thread.join();
}

TEST(ServerTest, ModelsEndpoint)
{
    int port = find_free_port();
    ASSERT_GT(port, 0);

    serius::server::Server server(static_cast<uint16_t>(port));
    server.set_model_name("serius-test-model");
    std::thread server_thread([&] { server.run(); });

    httplib::Client client("127.0.0.1", port);
    wait_for_server(client);

    auto models_res = client.Get("/v1/models");
    ASSERT_TRUE(models_res);
    EXPECT_EQ(models_res->status, 200);
    auto models_json = nlohmann::json::parse(models_res->body);
    EXPECT_EQ(models_json["object"], "list");
    ASSERT_FALSE(models_json["data"].empty());
    EXPECT_EQ(models_json["data"][0]["id"], "serius-test-model");

    auto single_model_res = client.Get("/v1/models/serius-test-model");
    ASSERT_TRUE(single_model_res);
    EXPECT_EQ(single_model_res->status, 200);
    auto single_json = nlohmann::json::parse(single_model_res->body);
    EXPECT_EQ(single_json["id"], "serius-test-model");

    server.stop();
    server_thread.join();
}

TEST(ServerTest, ModelsLoadRejectsMalformedHfRepoId)
{
    int port = find_free_port();
    ASSERT_GT(port, 0);

    serius::server::Server server(static_cast<uint16_t>(port));
    std::thread server_thread([&] { server.run(); });

    httplib::Client client("127.0.0.1", port);
    wait_for_server(client);

    const std::vector<std::string> payloads = {"hf://x\"; id > /tmp/p; echo \"", "hf://x/$(id)",
                                               "hf://x/`id`", "hf://../etc"};
    for (const auto &path : payloads) {
        auto res = client.Post("/v1/models/load", nlohmann::json{{"path", path}}.dump(), "application/json");
        ASSERT_TRUE(res);
        EXPECT_EQ(res->status, 400) << path;
        EXPECT_NE(res->body.find("invalid HuggingFace repo id"), std::string::npos) << path;
    }

    server.stop();
    server_thread.join();
}

TEST(ServerTest, LiveLLaMAChatCompletion)
{
    int port = find_free_port();
    ASSERT_GT(port, 0);

    serius::model::LLamaConfig config;
    config.vocab_size = 100;
    config.hidden_size = 64;
    config.num_attention_heads = 4;
    config.num_key_value_heads = 4;
    config.intermediate_size = 128;
    config.num_hidden_layers = 1;
    config.max_position_embeddings = 64;

    auto model = std::make_unique<serius::model::LLaMAModel>(config);
    auto tokenizer = std::make_unique<serius::BPETokenizer>();

    serius::server::Server server(static_cast<uint16_t>(port));
    server.set_model_name("llama-mini");
    server.set_llama_model(std::move(model), std::move(tokenizer));
    EXPECT_TRUE(server.has_model());

    std::thread server_thread([&] { server.run(); });

    httplib::Client client("127.0.0.1", port);
    wait_for_server(client);

    nlohmann::json req_body = {
        {"model", "llama-mini"},
        {"messages", {{{"role", "user"}, {"content", "Hello"}}}} ,
        {"max_tokens", 8},
        {"temperature", 0.0f}
    };

    auto res = client.Post("/v1/chat/completions", req_body.dump(), "application/json");
    ASSERT_TRUE(res);
    EXPECT_EQ(res->status, 200);

    auto res_json = nlohmann::json::parse(res->body);
    EXPECT_EQ(res_json["object"], "chat.completion");
    EXPECT_EQ(res_json["model"], "llama-mini");
    ASSERT_FALSE(res_json["choices"].empty());
    EXPECT_EQ(res_json["choices"][0]["message"]["role"], "assistant");
    EXPECT_GT(res_json["usage"]["total_tokens"].get<int>(), 0);

    server.stop();
    server_thread.join();
}

TEST(ServerTest, LiveLLaMAStreaming)
{
    int port = find_free_port();
    ASSERT_GT(port, 0);

    serius::model::LLamaConfig config;
    config.vocab_size = 100;
    config.hidden_size = 64;
    config.num_attention_heads = 4;
    config.num_key_value_heads = 4;
    config.intermediate_size = 128;
    config.num_hidden_layers = 1;
    config.max_position_embeddings = 64;

    auto model = std::make_unique<serius::model::LLaMAModel>(config);
    auto tokenizer = std::make_unique<serius::BPETokenizer>();

    serius::server::Server server(static_cast<uint16_t>(port));
    server.set_model_name("llama-stream");
    server.set_llama_model(std::move(model), std::move(tokenizer));

    std::thread server_thread([&] { server.run(); });

    httplib::Client client("127.0.0.1", port);
    wait_for_server(client);

    nlohmann::json req_body = {
        {"model", "llama-stream"},
        {"messages", {{{"role", "user"}, {"content", "Count to 5"}}}} ,
        {"max_tokens", 5},
        {"stream", true}
    };

    std::string stream_content;
    auto res = client.Post("/v1/chat/completions", req_body.dump(), "application/json");
    ASSERT_TRUE(res);
    EXPECT_EQ(res->status, 200);
    EXPECT_NE(res->body.find("data:"), std::string::npos);
    EXPECT_NE(res->body.find("[DONE]"), std::string::npos);

    server.stop();
    server_thread.join();
}

TEST(ServerTest, LiveLLaMAEmbeddings)
{
    int port = find_free_port();
    ASSERT_GT(port, 0);

    serius::model::LLamaConfig config;
    config.vocab_size = 100;
    config.hidden_size = 64;
    config.num_attention_heads = 4;
    config.num_key_value_heads = 4;
    config.intermediate_size = 128;
    config.num_hidden_layers = 1;
    config.max_position_embeddings = 64;

    auto model = std::make_unique<serius::model::LLaMAModel>(config);
    auto tokenizer = std::make_unique<serius::BPETokenizer>();

    serius::server::Server server(static_cast<uint16_t>(port));
    server.set_model_name("llama-embed");
    server.set_llama_model(std::move(model), std::move(tokenizer));

    std::thread server_thread([&] { server.run(); });

    httplib::Client client("127.0.0.1", port);
    wait_for_server(client);

    nlohmann::json req_body = {
        {"model", "llama-embed"},
        {"input", "Test embeddings input"}
    };

    auto res = client.Post("/v1/embeddings", req_body.dump(), "application/json");
    ASSERT_TRUE(res);
    EXPECT_EQ(res->status, 200);

    auto res_json = nlohmann::json::parse(res->body);
    EXPECT_EQ(res_json["object"], "list");
    ASSERT_FALSE(res_json["data"].empty());
    auto embedding = res_json["data"][0]["embedding"];
    EXPECT_EQ(embedding.size(), 64u);

    server.stop();
    server_thread.join();
}

TEST(ServerTest, MultiModelRegistry)
{
    int port = find_free_port();
    ASSERT_GT(port, 0);

    auto make_tiny_llama = [] {
        serius::model::LLamaConfig config;
        config.vocab_size = 100;
        config.hidden_size = 64;
        config.num_attention_heads = 4;
        config.num_key_value_heads = 4;
        config.intermediate_size = 128;
        config.num_hidden_layers = 1;
        config.max_position_embeddings = 64;
        return std::make_unique<serius::model::LLaMAModel>(config);
    };

    serius::server::Server server(static_cast<uint16_t>(port));
    server.set_model_name("alpha");
    server.set_llama_model(make_tiny_llama(), std::make_unique<serius::BPETokenizer>());
    server.set_model_name("beta");
    server.set_llama_model(make_tiny_llama(), std::make_unique<serius::BPETokenizer>());

    std::thread server_thread([&] { server.run(); });

    httplib::Client client("127.0.0.1", port);
    wait_for_server(client);

    // /v1/models lists both registered models.
    auto models_res = client.Get("/v1/models");
    ASSERT_TRUE(models_res);
    ASSERT_EQ(models_res->status, 200);
    auto models_json = nlohmann::json::parse(models_res->body);
    std::vector<std::string> ids;
    for (const auto &m : models_json["data"]) {
        ids.push_back(m["id"].get<std::string>());
    }
    EXPECT_NE(std::find(ids.begin(), ids.end(), "alpha"), ids.end());
    EXPECT_NE(std::find(ids.begin(), ids.end(), "beta"), ids.end());

    auto chat = [&](const std::string &model) {
        nlohmann::json body = {
            {"model", model},
            {"messages", {{{"role", "user"}, {"content", "Hi"}}}} ,
            {"max_tokens", 4},
            {"temperature", 0.0f}
        };
        return client.Post("/v1/chat/completions", body.dump(), "application/json");
    };

    // Both models answer; unknown name -> 404.
    auto res_a = chat("alpha");
    ASSERT_TRUE(res_a);
    EXPECT_EQ(res_a->status, 200);
    EXPECT_EQ(nlohmann::json::parse(res_a->body)["model"], "alpha");

    auto res_b = chat("beta");
    ASSERT_TRUE(res_b);
    EXPECT_EQ(res_b->status, 200);

    auto res_bad = chat("nope");
    ASSERT_TRUE(res_bad);
    EXPECT_EQ(res_bad->status, 404);

    // Unload alpha: chat on it now 404s, beta still works.
    auto del = client.Delete("/v1/models/alpha");
    ASSERT_TRUE(del);
    EXPECT_EQ(del->status, 200);

    auto res_a2 = chat("alpha");
    ASSERT_TRUE(res_a2);
    EXPECT_EQ(res_a2->status, 404);

    auto res_b2 = chat("beta");
    ASSERT_TRUE(res_b2);
    EXPECT_EQ(res_b2->status, 200);

    // Unloading a missing model -> 404.
    auto del2 = client.Delete("/v1/models/alpha");
    ASSERT_TRUE(del2);
    EXPECT_EQ(del2->status, 404);

    server.stop();
    server_thread.join();
}

TEST(ServerTest, ConcurrentChatCompletions)
{
    int port = find_free_port();
    ASSERT_GT(port, 0);

    serius::model::LLamaConfig config;
    config.vocab_size = 100;
    config.hidden_size = 64;
    config.num_attention_heads = 4;
    config.num_key_value_heads = 4;
    config.intermediate_size = 128;
    config.num_hidden_layers = 1;
    config.max_position_embeddings = 64;

    auto model = std::make_unique<serius::model::LLaMAModel>(config);
    auto tokenizer = std::make_unique<serius::BPETokenizer>();

    serius::server::Server server(static_cast<uint16_t>(port));
    server.set_model_name("llama-conc");
    server.set_llama_model(std::move(model), std::move(tokenizer));

    std::thread server_thread([&] { server.run(); });

    httplib::Client probe("127.0.0.1", port);
    wait_for_server(probe);

    // 10 parallel chat requests: inference is serialized by inference_mutex_,
    // so every request must still complete with 200 — no crash, no 500s.
    constexpr int kClients = 10;
    std::vector<int> statuses(kClients, -1);
    std::vector<std::string> errors(kClients);
    std::vector<std::thread> workers;
    workers.reserve(kClients);
    for (int i = 0; i < kClients; ++i) {
        workers.emplace_back([&, i] {
            httplib::Client client("127.0.0.1", port);
            client.set_connection_timeout(10);
            client.set_read_timeout(30);
            nlohmann::json body = {
                {"model", "llama-conc"},
                {"messages", {{{"role", "user"}, {"content", "Hi " + std::to_string(i)}}}} ,
                {"max_tokens", 4},
                {"temperature", 0.0f}
            };
            auto res = client.Post("/v1/chat/completions", body.dump(), "application/json");
            if (res) {
                statuses[i] = res->status;
            } else {
                errors[i] = res.error() == httplib::Error::Success ? "" : httplib::to_string(res.error());
            }
        });
    }
    for (auto &t : workers) t.join();

    for (int i = 0; i < kClients; ++i) {
        EXPECT_EQ(statuses[i], 200) << "client " << i << " error: " << errors[i];
    }

    server.stop();
    server_thread.join();
}

TEST(ServerTest, GuardrailsBlockInput)
{
    int port = find_free_port();
    ASSERT_GT(port, 0);

    serius::server::ServerConfig config;
    config.port = static_cast<uint16_t>(port);
    config.enable_guardrails = true;
    config.guardrail_phrases = {"forbidden"};

    // No model loaded: the fallback echo path still exercises the guardrail
    // checks (input rejection happens before generation).
    serius::server::Server server(config);
    std::thread server_thread([&] { server.run(); });

    httplib::Client client("127.0.0.1", port);
    wait_for_server(client);

    nlohmann::json bad = {
        {"messages", {{{"role", "user"}, {"content", "say the forbidden word"}}}} ,
        {"max_tokens", 4}
    };
    auto res_bad = client.Post("/v1/chat/completions", bad.dump(), "application/json");
    ASSERT_TRUE(res_bad);
    EXPECT_EQ(res_bad->status, 400);
    EXPECT_NE(res_bad->body.find("guardrails"), std::string::npos);

    // Case-insensitive: "FORBIDDEN" must also be blocked.
    nlohmann::json bad2 = {
        {"messages", {{{"role", "user"}, {"content", "FORBIDDEN fruit"}}}} ,
        {"max_tokens", 4}
    };
    auto res_bad2 = client.Post("/v1/chat/completions", bad2.dump(), "application/json");
    ASSERT_TRUE(res_bad2);
    EXPECT_EQ(res_bad2->status, 400);

    nlohmann::json ok = {
        {"messages", {{{"role", "user"}, {"content", "hello there"}}}} ,
        {"max_tokens", 4}
    };
    auto res_ok = client.Post("/v1/chat/completions", ok.dump(), "application/json");
    ASSERT_TRUE(res_ok);
    EXPECT_EQ(res_ok->status, 200);

    server.stop();
    server_thread.join();
}

// --- Minimal WebSocket client (RFC 6455) for the ws_port E2E test ---
#if defined(_WIN32)
using ws_fd_t = SOCKET;
constexpr ws_fd_t kWsBad = INVALID_SOCKET;
void ws_test_close(ws_fd_t fd) { closesocket(fd); }
int ws_test_send(ws_fd_t fd, const char *d, size_t n) { return send(fd, d, static_cast<int>(n), 0); }
int ws_test_recv(ws_fd_t fd, char *d, size_t n) { return recv(fd, d, static_cast<int>(n), 0); }
#else
using ws_fd_t = int;
constexpr ws_fd_t kWsBad = -1;
void ws_test_close(ws_fd_t fd) { close(fd); }
int ws_test_send(ws_fd_t fd, const char *d, size_t n) { return send(fd, d, n, MSG_NOSIGNAL); }
int ws_test_recv(ws_fd_t fd, char *d, size_t n) { return recv(fd, d, n, 0); }
#endif

bool ws_test_read_full(ws_fd_t fd, char *dst, size_t len)
{
    size_t off = 0;
    while (off < len) {
        const int n = ws_test_recv(fd, dst + off, len - off);
        if (n <= 0) {
            return false;
        }
        off += static_cast<size_t>(n);
    }
    return true;
}

// Returns connected+handshaken fd or kWsBad.
ws_fd_t ws_test_connect(int port)
{
    ws_fd_t fd = socket(AF_INET, SOCK_STREAM, 0);
    if (fd == kWsBad) {
        return kWsBad;
    }
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(static_cast<uint16_t>(port));
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    if (connect(fd, reinterpret_cast<sockaddr *>(&addr), sizeof(addr)) != 0) {
        ws_test_close(fd);
        return kWsBad;
    }
    const std::string hs = "GET / HTTP/1.1\r\nHost: 127.0.0.1\r\nUpgrade: websocket\r\n"
                           "Connection: Upgrade\r\nSec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\n"
                           "Sec-WebSocket-Version: 13\r\n\r\n";
    if (ws_test_send(fd, hs.data(), hs.size()) != static_cast<int>(hs.size())) {
        ws_test_close(fd);
        return kWsBad;
    }
    std::string resp;
    char buf[512];
    while (resp.find("\r\n\r\n") == std::string::npos && resp.size() < 8192) {
        const int n = ws_test_recv(fd, buf, sizeof(buf));
        if (n <= 0) {
            ws_test_close(fd);
            return kWsBad;
        }
        resp.append(buf, static_cast<size_t>(n));
    }
    if (resp.find("101") == std::string::npos) {
        ws_test_close(fd);
        return kWsBad;
    }
    return fd;
}

// Client frames MUST be masked (RFC 6455 §5.3).
bool ws_test_send_text(ws_fd_t fd, const std::string &payload)
{
    std::string frame;
    frame.push_back(static_cast<char>(0x81));  // FIN + text
    const size_t len = payload.size();
    const uint8_t mask[4] = {0x12, 0x34, 0x56, 0x78};
    if (len < 126) {
        frame.push_back(static_cast<char>(0x80 | len));
    } else {
        frame.push_back(static_cast<char>(0x80 | 126));
        frame.push_back(static_cast<char>((len >> 8) & 0xFF));
        frame.push_back(static_cast<char>(len & 0xFF));
    }
    frame.append(reinterpret_cast<const char *>(mask), 4);
    for (size_t i = 0; i < len; ++i) {
        frame.push_back(static_cast<char>(payload[i] ^ mask[i & 3]));
    }
    size_t off = 0;
    while (off < frame.size()) {
        const int n = ws_test_send(fd, frame.data() + off, frame.size() - off);
        if (n <= 0) {
            return false;
        }
        off += static_cast<size_t>(n);
    }
    return true;
}

// Read one server frame (unmasked); appends payload, returns opcode or -1.
int ws_test_recv_frame(ws_fd_t fd, std::string &payload)
{
    char hdr[2];
    if (!ws_test_read_full(fd, hdr, 2)) {
        return -1;
    }
    const uint8_t opcode = static_cast<uint8_t>(hdr[0] & 0x0F);
    uint64_t len = static_cast<uint8_t>(hdr[1] & 0x7F);
    if (len == 126) {
        char ext[2];
        if (!ws_test_read_full(fd, ext, 2)) {
            return -1;
        }
        len = (static_cast<uint64_t>(static_cast<uint8_t>(ext[0])) << 8) |
              static_cast<uint64_t>(static_cast<uint8_t>(ext[1]));
    } else if (len == 127) {
        char ext[8];
        if (!ws_test_read_full(fd, ext, 8)) {
            return -1;
        }
        len = 0;
        for (int i = 0; i < 8; ++i) {
            len = (len << 8) | static_cast<uint8_t>(ext[i]);
        }
    }
    payload.assign(len, '\0');
    if (len > 0 && !ws_test_read_full(fd, payload.data(), len)) {
        return -1;
    }
    return static_cast<int>(opcode);
}

}  // namespace

TEST(ServerTest, WebSocketStreaming)
{
#if defined(_WIN32)
    WSADATA wsa;
    ASSERT_EQ(WSAStartup(MAKEWORD(2, 2), &wsa), 0);
#endif
    int port = find_free_port();
    int ws_port = find_free_port();
    ASSERT_GT(port, 0);
    ASSERT_GT(ws_port, 0);

    serius::model::LLamaConfig config;
    config.vocab_size = 100;
    config.hidden_size = 64;
    config.num_attention_heads = 4;
    config.num_key_value_heads = 4;
    config.intermediate_size = 128;
    config.num_hidden_layers = 1;
    config.max_position_embeddings = 64;

    serius::server::ServerConfig server_cfg;
    server_cfg.port = static_cast<uint16_t>(port);
    server_cfg.ws_port = static_cast<uint16_t>(ws_port);
    serius::server::Server server(server_cfg);
    server.set_model_name("llama-ws");
    server.set_llama_model(std::make_unique<serius::model::LLaMAModel>(config),
                           std::make_unique<serius::BPETokenizer>());

    std::thread server_thread([&] { server.run(); });

    httplib::Client probe("127.0.0.1", port);
    wait_for_server(probe);

    // Wait for the WS listener to accept (it starts inside run()).
    ws_fd_t fd = kWsBad;
    for (int i = 0; i < 50 && fd == kWsBad; ++i) {
        fd = ws_test_connect(ws_port);
        if (fd == kWsBad) {
            std::this_thread::sleep_for(std::chrono::milliseconds(50));
        }
    }
    ASSERT_NE(fd, kWsBad) << "WS handshake failed";

    const std::string req = nlohmann::json{
        {"model", "llama-ws"},
        {"messages", {{{"role", "user"}, {"content", "Hi"}}}} ,
        {"max_tokens", 4}
    }.dump();
    ASSERT_TRUE(ws_test_send_text(fd, req));

    std::string all;
    std::string frame_payload;
    for (int i = 0; i < 100; ++i) {
        const int op = ws_test_recv_frame(fd, frame_payload);
        ASSERT_GE(op, 0) << "connection closed early";
        all += frame_payload;
        if (all.find("[DONE]") != std::string::npos) {
            break;
        }
    }
    EXPECT_NE(all.find("data:"), std::string::npos);
    EXPECT_NE(all.find("[DONE]"), std::string::npos);

    ws_test_close(fd);
    server.stop();
    server_thread.join();
}
