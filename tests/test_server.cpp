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

#include "server/gen_scheduler.h"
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

TEST(ServerTest, UserParamAndOpenAIErrorShape)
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
    server.set_model_name("llama-err");
    server.set_llama_model(std::move(model), std::move(tokenizer));

    std::thread server_thread([&] { server.run(); });

    httplib::Client client("127.0.0.1", port);
    wait_for_server(client);

    // "user" as a string is accepted (OpenAI parity: end-user id).
    nlohmann::json ok_body = {
        {"model", "llama-err"},
        {"messages", {{{"role", "user"}, {"content", "Hi"}}}} ,
        {"max_tokens", 4},
        {"user", "alice"}
    };
    auto res_ok = client.Post("/v1/chat/completions", ok_body.dump(), "application/json");
    ASSERT_TRUE(res_ok);
    EXPECT_EQ(res_ok->status, 200);

    // "user" with the wrong JSON type -> 400 naming the param.
    nlohmann::json bad_user = ok_body;
    bad_user["user"] = 123;
    auto res_user = client.Post("/v1/chat/completions", bad_user.dump(), "application/json");
    ASSERT_TRUE(res_user);
    EXPECT_EQ(res_user->status, 400);
    auto err_user = nlohmann::json::parse(res_user->body);
    EXPECT_EQ(err_user["error"]["type"], "invalid_request_error");
    EXPECT_EQ(err_user["error"]["param"], "user");
    EXPECT_TRUE(err_user["error"].contains("code"));

    // Invalid n (<= 0 or > 16) -> 400 with param "n"; missing input -> param "messages".
    nlohmann::json bad_n = ok_body;
    bad_n["n"] = 0;
    auto res_n = client.Post("/v1/chat/completions", bad_n.dump(), "application/json");
    ASSERT_TRUE(res_n);
    EXPECT_EQ(res_n->status, 400);
    EXPECT_EQ(nlohmann::json::parse(res_n->body)["error"]["param"], "n");

    nlohmann::json no_input = {{"model", "llama-err"}, {"max_tokens", 4}};
    auto res_no = client.Post("/v1/chat/completions", no_input.dump(), "application/json");
    ASSERT_TRUE(res_no);
    EXPECT_EQ(res_no->status, 400);
    EXPECT_EQ(nlohmann::json::parse(res_no->body)["error"]["param"], "messages");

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
ws_fd_t ws_test_connect(int port, const std::string &extra_headers = "")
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
                           "Sec-WebSocket-Version: 13\r\n" +
                           extra_headers + "\r\n";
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

TEST(ServerTest, BatchSchedulerConcurrent)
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

    // max_batch > 1 routes generation through LlamaGenScheduler: slots are
    // admitted, prefilled serially, then decode-stepped together via
    // llama_decode_batch — outside inference_mutex_.
    serius::server::ServerConfig server_cfg;
    server_cfg.port = static_cast<uint16_t>(port);
    server_cfg.max_batch = 8;
    serius::server::Server server(server_cfg);
    server.set_model_name("llama-batch");
    server.set_llama_model(std::make_unique<serius::model::LLaMAModel>(config),
                           std::make_unique<serius::BPETokenizer>());

    std::thread server_thread([&] { server.run(); });

    httplib::Client probe("127.0.0.1", port);
    wait_for_server(probe);

    // 8 concurrent requests == max_batch: every slot must complete.
    constexpr int kClients = 8;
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
                {"model", "llama-batch"},
                {"messages", {{{"role", "user"}, {"content", "Hi " + std::to_string(i)}}}} ,
                {"max_tokens", 4},
                {"temperature", 0.0f}
            };
            auto res = client.Post("/v1/chat/completions", body.dump(), "application/json");
            if (res) {
                statuses[i] = res->status;
                if (res->status == 200) {
                    const auto j = nlohmann::json::parse(res->body);
                    EXPECT_FALSE(j["choices"][0]["message"]["content"].get<std::string>().empty());
                }
            } else {
                errors[i] = httplib::to_string(res.error());
            }
        });
    }
    for (auto &t : workers) t.join();

    for (int i = 0; i < kClients; ++i) {
        EXPECT_EQ(statuses[i], 200) << "client " << i << " error: " << errors[i];
    }

    // Streaming path through the scheduler as well.
    httplib::Client client("127.0.0.1", port);
    nlohmann::json stream_body = {
        {"model", "llama-batch"},
        {"messages", {{{"role", "user"}, {"content", "stream"}}}} ,
        {"max_tokens", 3},
        {"stream", true}
    };
    auto sres = client.Post("/v1/chat/completions", stream_body.dump(), "application/json");
    ASSERT_TRUE(sres);
    EXPECT_EQ(sres->status, 200);
    EXPECT_NE(sres->body.find("[DONE]"), std::string::npos);

    server.stop();
    server_thread.join();
}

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

TEST(ServerTest, BatchSchedulerMetricsAndZeroMaxTokens)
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

    serius::server::ServerConfig server_cfg;
    server_cfg.port = static_cast<uint16_t>(port);
    server_cfg.max_batch = 4;
    serius::server::Server server(server_cfg);
    server.set_model_name("llama-metrics");
    server.set_llama_model(std::make_unique<serius::model::LLaMAModel>(config),
                           std::make_unique<serius::BPETokenizer>());

    std::thread server_thread([&] { server.run(); });
    httplib::Client probe("127.0.0.1", port);
    wait_for_server(probe);

    // max_tokens: 0 should complete cleanly with 0 completion tokens.
    {
        nlohmann::json body = {
            {"model", "llama-metrics"},
            {"messages", {{{"role", "user"}, {"content", "zero"}}}},
            {"max_tokens", 0},
        };
        auto res = probe.Post("/v1/chat/completions", body.dump(), "application/json");
        ASSERT_TRUE(res);
        ASSERT_EQ(res->status, 200);
        auto j = nlohmann::json::parse(res->body);
        EXPECT_EQ(j["choices"][0]["finish_reason"], "length");
        EXPECT_EQ(j["usage"]["completion_tokens"], 0);
    }

    // Run 4 concurrent batched requests so tokens are generated through the scheduler.
    constexpr int kClients = 4;
    std::vector<int> statuses(kClients, 0);
    std::vector<std::thread> workers;
    for (int i = 0; i < kClients; ++i) {
        workers.emplace_back([&, i] {
            httplib::Client c("127.0.0.1", port);
            c.set_read_timeout(30, 0);
            nlohmann::json body = {
                {"model", "llama-metrics"},
                {"messages", {{{"role", "user"}, {"content", "hi " + std::to_string(i)}}}},
                {"max_tokens", 4},
                {"temperature", 0.0},
            };
            if (auto r = c.Post("/v1/chat/completions", body.dump(), "application/json")) {
                statuses[i] = r->status;
            }
        });
    }
    for (auto &t : workers) t.join();
    for (int s : statuses) EXPECT_EQ(s, 200);

    // Check Prometheus text metrics and JSON metrics.
    auto prom = probe.Get("/metrics");
    ASSERT_TRUE(prom);
    EXPECT_EQ(prom->status, 200);
    EXPECT_NE(prom->body.find("llm_scheduler_running_slots 0"), std::string::npos);
    EXPECT_NE(prom->body.find("llm_scheduler_waiting_slots 0"), std::string::npos);
    EXPECT_NE(prom->body.find("llm_requests_cancelled_total 0"), std::string::npos);
    EXPECT_NE(prom->body.find("llm_requests_timed_out_total 0"), std::string::npos);

    auto jm_res = probe.Get("/metrics", httplib::Headers{{"Accept", "application/json"}});
    ASSERT_TRUE(jm_res);
    EXPECT_EQ(jm_res->status, 200);
    auto jm = nlohmann::json::parse(jm_res->body);
    EXPECT_GE(jm["requests_total"].get<long long>(), 5);
    EXPECT_GT(jm["tokens_generated_total"].get<long long>(), 0);
    EXPECT_EQ(jm["active_requests"].get<int>(), 0);
    EXPECT_EQ(jm["scheduler_running_slots"].get<int>(), 0);
    EXPECT_EQ(jm["scheduler_waiting_slots"].get<int>(), 0);

    server.stop();
    server_thread.join();
}

TEST(ServerTest, BatchSchedulerQueueFullCancelAndTimeout)
{
    // 1) Direct scheduler tests for cancel + timeout + queue-full metrics.
    {
        serius::model::LLamaConfig config;
        config.vocab_size = 100;
        config.hidden_size = 64;
        config.num_attention_heads = 4;
        config.num_key_value_heads = 4;
        config.intermediate_size = 128;
        config.num_hidden_layers = 1;
        config.max_position_embeddings = 64;

        serius::model::LLaMAModel model(config);
        serius::BPETokenizer tok;
        serius::server::InferenceMetrics metrics;
        serius::server::LlamaGenScheduler sched(model, tok, /*max_batch=*/2, /*max_waiting=*/4, &metrics);

        serius::server::GenParams gp;
        gp.max_new_tokens = 200;
        gp.temperature = 0.0f;
        gp.timeout_ms = 1;
        auto s_to = sched.submit("timeout probe", gp);
        ASSERT_TRUE(s_to);
        auto r_to = serius::server::gen_slot_result(s_to, 5000);
        EXPECT_EQ(r_to.finish_reason, "timeout");
        EXPECT_GE(metrics.requests_timed_out(), 1);

        gp.timeout_ms = 0;
        auto s_can = sched.submit("cancel probe", gp);
        ASSERT_TRUE(s_can);
        s_can->cancel();
        auto r_can = serius::server::gen_slot_result(s_can, 5000);
        EXPECT_EQ(r_can.finish_reason, "cancelled");
        EXPECT_GE(metrics.requests_cancelled(), 1);

        EXPECT_EQ(metrics.scheduler_running(), 0);
        EXPECT_EQ(metrics.scheduler_waiting(), 0);
    }

    // 2) HTTP 503 when waiting queue is full (max_waiting=0) + 400 on negative timeout_ms.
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

        serius::server::ServerConfig server_cfg;
        server_cfg.port = static_cast<uint16_t>(port);
        server_cfg.max_batch = 2;
        server_cfg.max_waiting = 0;  // reject every submission cleanly
        serius::server::Server server(server_cfg);
        server.set_model_name("llama-qfull");
        server.set_llama_model(std::make_unique<serius::model::LLaMAModel>(config),
                               std::make_unique<serius::BPETokenizer>());

        std::thread server_thread([&] { server.run(); });
        httplib::Client probe("127.0.0.1", port);
        wait_for_server(probe);

        nlohmann::json bad_to = {
            {"model", "llama-qfull"},
            {"messages", {{{"role", "user"}, {"content", "hi"}}}},
            {"timeout_ms", -5},
        };
        auto r_bad = probe.Post("/v1/chat/completions", bad_to.dump(), "application/json");
        ASSERT_TRUE(r_bad);
        EXPECT_EQ(r_bad->status, 400);

        nlohmann::json body = {
            {"model", "llama-qfull"},
            {"messages", {{{"role", "user"}, {"content", "hi"}}}},
            {"max_tokens", 4},
        };
        auto r_full = probe.Post("/v1/chat/completions", body.dump(), "application/json");
        ASSERT_TRUE(r_full);
        EXPECT_EQ(r_full->status, 503);
        auto jf = nlohmann::json::parse(r_full->body);
        EXPECT_EQ(jf["error"]["code"], "queue_full");

        auto jm_res = probe.Get("/metrics", httplib::Headers{{"Accept", "application/json"}});
        ASSERT_TRUE(jm_res);
        auto jm = nlohmann::json::parse(jm_res->body);
        EXPECT_EQ(jm["active_requests"].get<int>(), 0);
        EXPECT_GE(jm["requests_rejected_total"].get<long long>(), 1);

        server.stop();
        server_thread.join();
    }

    // 3) HTTP 504 on timeout_ms = 1 when generation takes > 1 ms.
    {
        int port = find_free_port();
        ASSERT_GT(port, 0);

        serius::model::LLamaConfig config;
        config.vocab_size = 256;
        config.hidden_size = 256;
        config.num_attention_heads = 4;
        config.num_key_value_heads = 4;
        config.intermediate_size = 512;
        config.num_hidden_layers = 4;
        config.max_position_embeddings = 512;

        serius::server::ServerConfig server_cfg;
        server_cfg.port = static_cast<uint16_t>(port);
        server_cfg.max_batch = 2;
        serius::server::Server server(server_cfg);
        server.set_model_name("llama-to");
        server.set_llama_model(std::make_unique<serius::model::LLaMAModel>(config),
                               std::make_unique<serius::BPETokenizer>());

        std::thread server_thread([&] { server.run(); });
        httplib::Client probe("127.0.0.1", port);
        probe.set_read_timeout(30, 0);
        wait_for_server(probe);

        nlohmann::json body = {
            {"model", "llama-to"},
            {"messages", {{{"role", "user"}, {"content", "long generation"}}}},
            {"max_tokens", 300},
            {"temperature", 0.0},
            {"timeout_ms", 1},
        };
        auto res = probe.Post("/v1/chat/completions", body.dump(), "application/json");
        ASSERT_TRUE(res);
        EXPECT_EQ(res->status, 504);
        auto j = nlohmann::json::parse(res->body);
        EXPECT_EQ(j["error"]["code"], "timeout");

        server.stop();
        server_thread.join();
    }
}

TEST(ServerTest, RagUnavailableWhenDisabled)
{
    int port = find_free_port();
    ASSERT_GT(port, 0);

    serius::server::Server server(static_cast<uint16_t>(port));
    std::thread server_thread([&] { server.run(); });
    httplib::Client client("127.0.0.1", port);
    wait_for_server(client);

    auto g = client.Get("/v1/rag/documents");
    ASSERT_TRUE(g);
#ifdef SERIUS_EXPERIMENTAL_RAG
    EXPECT_EQ(g->status, 503);
    auto jg = nlohmann::json::parse(g->body);
    EXPECT_EQ(jg["error"]["type"], "rag_unavailable");

    auto p = client.Post("/v1/rag/query", "{\"query\":\"hello\"}", "application/json");
    ASSERT_TRUE(p);
    EXPECT_EQ(p->status, 503);
#else
    EXPECT_EQ(g->status, 404);
#endif

    server.stop();
    server_thread.join();
}

#ifdef SERIUS_EXPERIMENTAL_RAG
TEST(ServerTest, RagCrudAndQuery)
{
    int port = find_free_port();
    ASSERT_GT(port, 0);

    serius::server::ServerConfig cfg;
    cfg.port = static_cast<uint16_t>(port);
    cfg.rag_enabled = true;
    cfg.rag_index_path.clear();  // in-memory only
    cfg.rag_embedding_dim = 64;
    cfg.rag_chunk_size = 200;
    cfg.rag_chunk_overlap = 20;
    cfg.rag_top_k = 3;
    cfg.rag_threshold = 0.5f;
    cfg.rag_hybrid = true;

    serius::server::Server server(cfg);
    std::thread server_thread([&] { server.run(); });
    httplib::Client client("127.0.0.1", port);
    wait_for_server(client);

    // Bad inputs
    auto bad_json = client.Post("/v1/rag/documents", "{bad", "application/json");
    ASSERT_TRUE(bad_json);
    EXPECT_EQ(bad_json->status, 400);

    auto no_text = client.Post("/v1/rag/documents", "{\"id\":\"empty\"}", "application/json");
    ASSERT_TRUE(no_text);
    EXPECT_EQ(no_text->status, 400);

    // Ingest two documents
    auto ing1 = client.Post(
        "/v1/rag/documents",
        nlohmann::json{{"id", "doc_alpha"},
                       {"text", "Serius uses CUDA graphs and continuous batching for fast LLM serving."},
                       {"metadata", {{"topic", "inference"}}}}
            .dump(),
        "application/json");
    ASSERT_TRUE(ing1);
    ASSERT_EQ(ing1->status, 200);
    auto j1 = nlohmann::json::parse(ing1->body);
    EXPECT_EQ(j1["id"], "doc_alpha");
    EXPECT_GE(j1["chunks"].get<size_t>(), 1u);

    auto ing2 = client.Post(
        "/v1/rag/documents",
        nlohmann::json{{"id", "doc_beta"},
                       {"text", "Bananas and strawberries are delicious summer fruits."}}
            .dump(),
        "application/json");
    ASSERT_TRUE(ing2);
    ASSERT_EQ(ing2->status, 200);

    // List documents
    auto lst = client.Get("/v1/rag/documents");
    ASSERT_TRUE(lst);
    ASSERT_EQ(lst->status, 200);
    auto jl = nlohmann::json::parse(lst->body);
    EXPECT_EQ(jl["documents"].size(), 2u);
    EXPECT_GE(jl["total_chunks"].get<size_t>(), 2u);

    // Query validation + retrieval
    auto bad_q = client.Post("/v1/rag/query", "{\"query\":\"\"}", "application/json");
    ASSERT_TRUE(bad_q);
    EXPECT_EQ(bad_q->status, 400);

    auto bad_k = client.Post("/v1/rag/query", "{\"query\":\"CUDA\",\"top_k\":-1}", "application/json");
    ASSERT_TRUE(bad_k);
    EXPECT_EQ(bad_k->status, 400);

    auto qres = client.Post(
        "/v1/rag/query",
        nlohmann::json{{"query", "CUDA graphs continuous batching"}, {"top_k", 1}}.dump(),
        "application/json");
    ASSERT_TRUE(qres);
    ASSERT_EQ(qres->status, 200);
    auto jq = nlohmann::json::parse(qres->body);
    ASSERT_EQ(jq["data"].size(), 1u);
    EXPECT_EQ(jq["data"][0]["metadata"]["doc_id"], "doc_alpha");

    // Delete one document
    auto del = client.Delete("/v1/rag/documents/doc_alpha");
    ASSERT_TRUE(del);
    ASSERT_EQ(del->status, 200);
    auto jd = nlohmann::json::parse(del->body);
    EXPECT_EQ(jd["removed"], "doc_alpha");
    EXPECT_GE(jd["chunks_removed"].get<size_t>(), 1u);

    auto list_after_del = client.Get("/v1/rag/documents");
    ASSERT_TRUE(list_after_del);
    auto jl2 = nlohmann::json::parse(list_after_del->body);
    ASSERT_EQ(jl2["documents"].size(), 1u);
    EXPECT_EQ(jl2["documents"][0]["id"], "doc_beta");

    // Clear index
    auto clr = client.Post("/v1/rag/clear", "", "application/json");
    ASSERT_TRUE(clr);
    ASSERT_EQ(clr->status, 200);
    auto list_after_clear = client.Get("/v1/rag/documents");
    ASSERT_TRUE(list_after_clear);
    EXPECT_EQ(nlohmann::json::parse(list_after_clear->body)["total_chunks"], 0);

    server.stop();
    server_thread.join();
}

TEST(ServerTest, RagChatCompletionInjection)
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
    config.max_position_embeddings = 256;

    serius::server::ServerConfig cfg;
    cfg.port = static_cast<uint16_t>(port);
    cfg.rag_enabled = true;
    cfg.rag_index_path.clear();
    cfg.rag_embedding_dim = 64;
    cfg.rag_hybrid = true;

    serius::server::Server server(cfg);
    server.set_model_name("llama-rag");
    server.set_llama_model(std::make_unique<serius::model::LLaMAModel>(config),
                           std::make_unique<serius::BPETokenizer>());

    std::thread server_thread([&] { server.run(); });
    httplib::Client client("127.0.0.1", port);
    wait_for_server(client);

    auto ing = client.Post(
        "/v1/rag/documents",
        nlohmann::json{{"id", "flux_doc"},
                       {"text", "The quantum flux capacitor requires exactly 1.21 gigawatts of power."}}
            .dump(),
        "application/json");
    ASSERT_TRUE(ing);
    ASSERT_EQ(ing->status, 200);

    // Invalid "rag" type -> 400
    auto r_bad = client.Post(
        "/v1/chat/completions",
        nlohmann::json{{"model", "llama-rag"},
                       {"messages", {{{"role", "user"}, {"content", "quantum flux capacitor"}}}},
                       {"rag", "not_a_bool"}}
            .dump(),
        "application/json");
    ASSERT_TRUE(r_bad);
    EXPECT_EQ(r_bad->status, 400);

    // Baseline without RAG
    auto r_no = client.Post(
        "/v1/chat/completions",
        nlohmann::json{{"model", "llama-rag"},
                       {"messages", {{{"role", "user"}, {"content", "quantum flux capacitor"}}}},
                       {"max_tokens", 2},
                       {"rag", false}}
            .dump(),
        "application/json");
    ASSERT_TRUE(r_no);
    ASSERT_EQ(r_no->status, 200);
    const size_t base_prompt_tokens =
        nlohmann::json::parse(r_no->body)["usage"]["prompt_tokens"].get<size_t>();

    auto qchk = client.Post(
        "/v1/rag/query",
        nlohmann::json{{"query", "quantum flux capacitor"}, {"top_k", 1}}.dump(),
        "application/json");
    ASSERT_TRUE(qchk);
    ASSERT_EQ(qchk->status, 200);
    EXPECT_FALSE(nlohmann::json::parse(qchk->body)["data"].empty()) << "qchk=" << qchk->body;

    // With RAG: retrieved context chunk is injected into the prompt
    auto r_yes = client.Post(
        "/v1/chat/completions",
        nlohmann::json{{"model", "llama-rag"},
                       {"messages", {{{"role", "user"}, {"content", "quantum flux capacitor"}}}},
                       {"max_tokens", 2},
                       {"rag", {{"enabled", true}, {"top_k", 1}}}}
            .dump(),
        "application/json");
    ASSERT_TRUE(r_yes);
    ASSERT_EQ(r_yes->status, 200);
    const size_t rag_prompt_tokens =
        nlohmann::json::parse(r_yes->body)["usage"]["prompt_tokens"].get<size_t>();
    EXPECT_GT(rag_prompt_tokens, base_prompt_tokens) << "r_yes=" << r_yes->body;

    server.stop();
    server_thread.join();
}
#endif

TEST(ServerTest, ApiKeyAuthHttpAndWs)
{
    const int port = find_free_port();
    const int ws_port = find_free_port();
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

    serius::server::ServerConfig cfg;
    cfg.port = static_cast<uint16_t>(port);
    cfg.ws_port = static_cast<uint16_t>(ws_port);
    cfg.api_keys = {"sk-test-alpha", "sk-test-beta"};

    serius::server::Server server(cfg);
    server.set_model_name("llama-auth");
    server.set_llama_model(std::make_unique<serius::model::LLaMAModel>(config),
                           std::make_unique<serius::BPETokenizer>());

    std::thread server_thread([&] { server.run(); });
    httplib::Client client("127.0.0.1", port);
    wait_for_server(client);

    // /health and /metrics remain accessible without API key for probes.
    auto r_health = client.Get("/health");
    ASSERT_TRUE(r_health);
    EXPECT_EQ(r_health->status, 200);

    // Unauthenticated /v1/* requests -> 401 OpenAI authentication_error.
    auto r_no_key = client.Get("/v1/models");
    ASSERT_TRUE(r_no_key);
    EXPECT_EQ(r_no_key->status, 401);
    EXPECT_EQ(nlohmann::json::parse(r_no_key->body)["error"]["code"], "invalid_api_key");

    const nlohmann::json chat_body = {{"model", "llama-auth"},
                                      {"messages", {{{"role", "user"}, {"content", "Hi"}}}},
                                      {"max_tokens", 2}};
    auto r_bad_key = client.Post("/v1/chat/completions", {{"Authorization", "Bearer wrong"}},
                                 chat_body.dump(), "application/json");
    ASSERT_TRUE(r_bad_key);
    EXPECT_EQ(r_bad_key->status, 401);

    // Valid Bearer token -> 200.
    auto r_bearer = client.Post("/v1/chat/completions", {{"Authorization", "Bearer sk-test-alpha"}},
                                chat_body.dump(), "application/json");
    ASSERT_TRUE(r_bearer);
    EXPECT_EQ(r_bearer->status, 200);

    // Valid X-API-Key header -> 200.
    auto r_xkey = client.Get("/v1/models", httplib::Headers{{"X-API-Key", "sk-test-beta"}});
    ASSERT_TRUE(r_xkey);
    EXPECT_EQ(r_xkey->status, 200);

    // WebSocket upgrade without key must fail; with valid Bearer key must succeed.
    // Wait briefly for ws listener socket bind.
    ws_fd_t bad_ws = kWsBad;
    for (int attempt = 0; attempt < 20; ++attempt) {
        bad_ws = ws_test_connect(ws_port);
        if (bad_ws == kWsBad) {
            std::this_thread::sleep_for(std::chrono::milliseconds(15));
        } else {
            break;
        }
    }
    if (bad_ws != kWsBad) {
        ws_test_close(bad_ws);
        FAIL() << "Unauthorized WS handshake unexpectedly succeeded";
    }

    ws_fd_t ok_ws = kWsBad;
    for (int attempt = 0; attempt < 30; ++attempt) {
        ok_ws = ws_test_connect(ws_port, "Authorization: Bearer sk-test-alpha\r\n");
        if (ok_ws != kWsBad) break;
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
    }
    ASSERT_NE(ok_ws, kWsBad);
    ASSERT_TRUE(ws_test_send_text(ok_ws, chat_body.dump()));
    std::string ws_payload;
    bool got_done = false;
    for (int f = 0; f < 32; ++f) {
        std::string frame;
        const int op = ws_test_recv_frame(ok_ws, frame);
        if (op <= 0) break;
        ws_payload += frame;
        if (ws_payload.find("[DONE]") != std::string::npos) {
            got_done = true;
            break;
        }
    }
    ws_test_close(ok_ws);
    EXPECT_TRUE(got_done);

    server.stop();
    server_thread.join();
}

TEST(ServerTest, RateLimitTokenBucket)
{
    const int port = find_free_port();
    ASSERT_GT(port, 0);

    serius::server::ServerConfig cfg;
    cfg.port = static_cast<uint16_t>(port);
    cfg.rate_limit_rps = 1.0;
    cfg.rate_limit_burst = 2;

    serius::server::Server server(cfg);
    std::thread server_thread([&] { server.run(); });
    httplib::Client client("127.0.0.1", port);
    wait_for_server(client);

    auto r1 = client.Get("/v1/models");
    ASSERT_TRUE(r1);
    EXPECT_EQ(r1->status, 200);
    EXPECT_EQ(r1->get_header_value("X-RateLimit-Limit"), "2");

    auto r2 = client.Get("/v1/models");
    ASSERT_TRUE(r2);
    EXPECT_EQ(r2->status, 200);

    auto r3 = client.Get("/v1/models");
    ASSERT_TRUE(r3);
    EXPECT_EQ(r3->status, 429);
    EXPECT_FALSE(r3->get_header_value("Retry-After").empty());
    EXPECT_EQ(nlohmann::json::parse(r3->body)["error"]["code"], "rate_limit_exceeded");

    // Prometheus metrics reflect rate-limited rejections.
    auto r_metrics = client.Get("/metrics");
    ASSERT_TRUE(r_metrics);
    EXPECT_EQ(r_metrics->status, 200);
    EXPECT_NE(r_metrics->body.find("llm_requests_rate_limited_total 1"), std::string::npos);

    server.stop();
    server_thread.join();
}

TEST(ServerTest, MultiChoiceCompletionsAndStreaming)
{
    const int port = find_free_port();
    ASSERT_GT(port, 0);

    serius::model::LLamaConfig config;
    config.vocab_size = 100;
    config.hidden_size = 64;
    config.num_attention_heads = 4;
    config.num_key_value_heads = 4;
    config.intermediate_size = 128;
    config.num_hidden_layers = 1;
    config.max_position_embeddings = 64;

    serius::server::ServerConfig cfg;
    cfg.port = static_cast<uint16_t>(port);
    cfg.max_batch = 4;  // also exercises batched multi-choice scheduling

    serius::server::Server server(cfg);
    server.set_model_name("llama-n");
    server.set_llama_model(std::make_unique<serius::model::LLaMAModel>(config),
                           std::make_unique<serius::BPETokenizer>());

    std::thread server_thread([&] { server.run(); });
    httplib::Client client("127.0.0.1", port);
    client.set_read_timeout(30);
    wait_for_server(client);

    // 1) Chat completions n=3 non-stream
    nlohmann::json chat_req = {{"model", "llama-n"},
                               {"messages", {{{"role", "user"}, {"content", "Hello"}}}},
                               {"max_tokens", 3},
                               {"temperature", 0.8},
                               {"seed", 42},
                               {"n", 3}};
    auto r_chat = client.Post("/v1/chat/completions", chat_req.dump(), "application/json");
    ASSERT_TRUE(r_chat);
    ASSERT_EQ(r_chat->status, 200) << r_chat->body;
    auto j_chat = nlohmann::json::parse(r_chat->body);
    ASSERT_EQ(j_chat["choices"].size(), 3u);
    for (int i = 0; i < 3; ++i) {
        EXPECT_EQ(j_chat["choices"][i]["index"], i);
        EXPECT_EQ(j_chat["choices"][i]["message"]["role"], "assistant");
    }
    EXPECT_GT(j_chat["usage"]["completion_tokens"].get<size_t>(), 0u);
    EXPECT_EQ(j_chat["usage"]["total_tokens"].get<size_t>(),
              j_chat["usage"]["prompt_tokens"].get<size_t>() + j_chat["usage"]["completion_tokens"].get<size_t>());

    // 2) Legacy text completions n=2 non-stream
    nlohmann::json cmpl_req = {{"model", "llama-n"},
                               {"prompt", "Once upon a time"},
                               {"max_tokens", 3},
                               {"n", 2}};
    auto r_cmpl = client.Post("/v1/completions", cmpl_req.dump(), "application/json");
    ASSERT_TRUE(r_cmpl);
    ASSERT_EQ(r_cmpl->status, 200) << r_cmpl->body;
    auto j_cmpl = nlohmann::json::parse(r_cmpl->body);
    ASSERT_EQ(j_cmpl["choices"].size(), 2u);
    EXPECT_EQ(j_cmpl["choices"][0]["index"], 0);
    EXPECT_EQ(j_cmpl["choices"][1]["index"], 1);

    // 3) Chat completions n=2 streaming with include_usage
    nlohmann::json stream_req = {{"model", "llama-n"},
                                 {"messages", {{{"role", "user"}, {"content", "Stream"}}}},
                                 {"max_tokens", 3},
                                 {"n", 2},
                                 {"stream", true},
                                 {"stream_options", {{"include_usage", true}}}};
    auto r_stream = client.Post("/v1/chat/completions", stream_req.dump(), "application/json");
    ASSERT_TRUE(r_stream);
    ASSERT_EQ(r_stream->status, 200);
    EXPECT_NE(r_stream->body.find("\"index\":0"), std::string::npos) << r_stream->body;
    EXPECT_NE(r_stream->body.find("\"index\":1"), std::string::npos) << r_stream->body;
    EXPECT_NE(r_stream->body.find("\"usage\""), std::string::npos) << r_stream->body;
    EXPECT_NE(r_stream->body.find("[DONE]"), std::string::npos) << r_stream->body;

    server.stop();
    server_thread.join();
}
