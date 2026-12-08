// WebSocket (RFC 6455) listener for streaming chat completions.
//
// cpp-httplib has no WebSocket support, so this is a small standalone
// TCP listener on ServerConfig::ws_port. Protocol:
//   - standard HTTP Upgrade handshake (Sec-WebSocket-Key -> Accept)
//   - client sends one JSON text message per request, same fields as
//     POST /v1/chat/completions (messages|prompt, model, max_tokens,
//     temperature, top_k, top_p, stop, seed)
//   - server replies with one WS text message per SSE payload chunk
//     produced by stream_llama/stream_transformer ("data: {...}\n\n",
//     ending with "data: [DONE]\n\n")
//   - ping -> pong, close -> close; multiple requests per connection OK.

#include "server.h"

#include <spdlog/spdlog.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstring>
#include <memory>
#include <nlohmann/json.hpp>
#include <random>
#include <string>
#include <thread>
#include <vector>

#include "gen_scheduler.h"
#include "server_internal.h"

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <winsock2.h>
#include <ws2tcpip.h>
#pragma comment(lib, "ws2_32.lib")
#else
#include <arpa/inet.h>
#include <cerrno>
#include <netinet/in.h>
#include <poll.h>
#include <sys/socket.h>
#include <unistd.h>
#endif

namespace serius {
namespace server {
namespace {

#if defined(_WIN32)
using ws_sock_t = SOCKET;
constexpr ws_sock_t kWsInvalid = INVALID_SOCKET;
int ws_last_error()
{
    return WSAGetLastError();
}
void ws_close_sock(ws_sock_t fd)
{
    closesocket(fd);
}
int ws_shutdown_sock(ws_sock_t fd)
{
    return shutdown(fd, SD_BOTH);
}
bool ws_send_raw(ws_sock_t fd, const char *data, size_t len)
{
    size_t off = 0;
    while (off < len) {
        const int n = send(fd, data + off, static_cast<int>(len - off), 0);
        if (n <= 0) {
            return false;
        }
        off += static_cast<size_t>(n);
    }
    return true;
}
#else
using ws_sock_t = int;
constexpr ws_sock_t kWsInvalid = -1;
int ws_last_error()
{
    return errno;
}
void ws_close_sock(ws_sock_t fd)
{
    close(fd);
}
int ws_shutdown_sock(ws_sock_t fd)
{
    return shutdown(fd, SHUT_RDWR);
}
bool ws_send_raw(ws_sock_t fd, const char *data, size_t len)
{
    size_t off = 0;
    while (off < len) {
        const ssize_t n = send(fd, data + off, len - off, MSG_NOSIGNAL);
        if (n <= 0) {
            return false;
        }
        off += static_cast<size_t>(n);
    }
    return true;
}
#endif

// --- Minimal SHA-1 (for the Sec-WebSocket-Accept handshake) ---
struct Sha1
{
    uint32_t h[5] = {0x67452301u, 0xEFCDAB89u, 0x98BADCFEu, 0x10325476u, 0xC3D2E1F0u};
    uint64_t total = 0;
    std::vector<uint8_t> buf;

    static uint32_t rol(uint32_t v, int n) { return (v << n) | (v >> (32 - n)); }

    void block(const uint8_t *p)
    {
        uint32_t w[80];
        for (int i = 0; i < 16; ++i) {
            w[i] = (uint32_t(p[i * 4]) << 24) | (uint32_t(p[i * 4 + 1]) << 16) | (uint32_t(p[i * 4 + 2]) << 8) |
                   uint32_t(p[i * 4 + 3]);
        }
        for (int i = 16; i < 80; ++i) {
            w[i] = rol(w[i - 3] ^ w[i - 8] ^ w[i - 14] ^ w[i - 16], 1);
        }
        uint32_t a = h[0], b = h[1], c = h[2], d = h[3], e = h[4];
        for (int i = 0; i < 80; ++i) {
            uint32_t f, k;
            if (i < 20) {
                f = (b & c) | (~b & d);
                k = 0x5A827999u;
            } else if (i < 40) {
                f = b ^ c ^ d;
                k = 0x6ED9EBA1u;
            } else if (i < 60) {
                f = (b & c) | (b & d) | (c & d);
                k = 0x8F1BBCDCu;
            } else {
                f = b ^ c ^ d;
                k = 0xCA62C1D6u;
            }
            const uint32_t t = rol(a, 5) + f + e + k + w[i];
            e = d;
            d = c;
            c = rol(b, 30);
            b = a;
            a = t;
        }
        h[0] += a;
        h[1] += b;
        h[2] += c;
        h[3] += d;
        h[4] += e;
    }

    void update(const uint8_t *data, size_t len)
    {
        total += len;
        buf.insert(buf.end(), data, data + len);
        while (buf.size() >= 64) {
            block(buf.data());
            buf.erase(buf.begin(), buf.begin() + 64);
        }
    }

    std::array<uint8_t, 20> final()
    {
        const uint64_t bits = total * 8;
        const uint8_t pad = 0x80;
        update(&pad, 1);
        const uint8_t zero = 0;
        while (buf.size() != 56) {
            update(&zero, 1);
        }
        uint8_t lenbuf[8];
        for (int i = 0; i < 8; ++i) {
            lenbuf[i] = static_cast<uint8_t>(bits >> (56 - i * 8));
        }
        // update() would corrupt `total`; append the length block directly.
        buf.insert(buf.end(), lenbuf, lenbuf + 8);
        block(buf.data());
        std::array<uint8_t, 20> out{};
        for (int i = 0; i < 5; ++i) {
            out[i * 4] = static_cast<uint8_t>(h[i] >> 24);
            out[i * 4 + 1] = static_cast<uint8_t>(h[i] >> 16);
            out[i * 4 + 2] = static_cast<uint8_t>(h[i] >> 8);
            out[i * 4 + 3] = static_cast<uint8_t>(h[i]);
        }
        return out;
    }
};

std::string base64_encode(const uint8_t *data, size_t len)
{
    static const char tbl[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string out;
    out.reserve((len + 2) / 3 * 4);
    for (size_t i = 0; i < len; i += 3) {
        const uint32_t n = (uint32_t(data[i]) << 16) |
                           (i + 1 < len ? uint32_t(data[i + 1]) << 8 : 0) |
                           (i + 2 < len ? uint32_t(data[i + 2]) : 0);
        out.push_back(tbl[(n >> 18) & 63]);
        out.push_back(tbl[(n >> 12) & 63]);
        out.push_back(i + 1 < len ? tbl[(n >> 6) & 63] : '=');
        out.push_back(i + 2 < len ? tbl[n & 63] : '=');
    }
    return out;
}

constexpr char kWsGuid[] = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11";
constexpr size_t kWsMaxMessage = 1u << 20;  // 1 MiB
/// Same hard cap as the HTTP path (server.cpp): a huge max_tokens would pin
/// inference_mutex_ indefinitely.
constexpr size_t kWsMaxNewTokens = 32768;

/// Local copy of server.cpp's field_or (that one lives in an anonymous
/// namespace and is not visible here).
template <typename T>
T ws_field_or(const nlohmann::json &body, const char *key, const T &fallback, bool &types_ok)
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

bool ws_read_full(ws_sock_t fd, char *dst, size_t len)
{
    size_t off = 0;
    while (off < len) {
#if defined(_WIN32)
        const int n = recv(fd, dst + off, static_cast<int>(len - off), 0);
#else
        const ssize_t n = recv(fd, dst + off, len - off, 0);
#endif
        if (n <= 0) {
            return false;
        }
        off += static_cast<size_t>(n);
    }
    return true;
}

/// Send a single WS frame (text=1, binary=2, close=8, pong=10).
bool ws_send_frame(ws_sock_t fd, uint8_t opcode, const std::string &payload)
{
    std::string frame;
    frame.push_back(static_cast<char>(0x80 | opcode));
    const size_t len = payload.size();
    if (len < 126) {
        frame.push_back(static_cast<char>(len));
    } else if (len <= 0xFFFF) {
        frame.push_back(static_cast<char>(126));
        frame.push_back(static_cast<char>((len >> 8) & 0xFF));
        frame.push_back(static_cast<char>(len & 0xFF));
    } else {
        frame.push_back(static_cast<char>(127));
        for (int i = 7; i >= 0; --i) {
            frame.push_back(static_cast<char>((len >> (i * 8)) & 0xFF));
        }
    }
    frame += payload;
    return ws_send_raw(fd, frame.data(), frame.size());
}

/// Read one complete (possibly fragmented) message. Returns the opcode of
/// the final fragment (1=text, 2=binary) or a control opcode handled inline
/// (8=close -> returns false with *closed=true). `payload` accumulates
/// continuation fragments.
bool ws_recv_message(ws_sock_t fd, std::string &payload, bool &closed)
{
    payload.clear();
    bool fragmented = false;
    for (;;) {
        char hdr[2];
        if (!ws_read_full(fd, hdr, 2)) {
            return false;
        }
        const bool fin = (hdr[0] & 0x80) != 0;
        const uint8_t opcode = static_cast<uint8_t>(hdr[0] & 0x0F);
        const bool masked = (hdr[1] & 0x80) != 0;
        uint64_t len = static_cast<uint8_t>(hdr[1] & 0x7F);
        if (len == 126) {
            char ext[2];
            if (!ws_read_full(fd, ext, 2)) {
                return false;
            }
            len = (static_cast<uint64_t>(static_cast<uint8_t>(ext[0])) << 8) |
                  static_cast<uint64_t>(static_cast<uint8_t>(ext[1]));
        } else if (len == 127) {
            char ext[8];
            if (!ws_read_full(fd, ext, 8)) {
                return false;
            }
            len = 0;
            for (int i = 0; i < 8; ++i) {
                len = (len << 8) | static_cast<uint8_t>(ext[i]);
            }
        }
        if (len > kWsMaxMessage) {
            return false;
        }
        char mask[4] = {0, 0, 0, 0};
        if (masked && !ws_read_full(fd, mask, 4)) {
            return false;
        }
        std::string data(len, '\0');
        if (len > 0 && !ws_read_full(fd, data.data(), len)) {
            return false;
        }
        if (masked) {
            for (size_t i = 0; i < len; ++i) {
                data[i] = static_cast<char>(data[i] ^ mask[i & 3]);
            }
        }

        // Control frames (close/ping/pong) are never fragmented.
        if (opcode == 0x8) {
            closed = true;
            ws_send_frame(fd, 0x8, "");
            return false;
        }
        if (opcode == 0x9) {
            ws_send_frame(fd, 0xA, data);
            if (fin) {
                continue;
            }
            return true;  // ping is always final; defensive
        }
        if (opcode == 0xA) {
            continue;  // pong: ignore
        }

        if (opcode == 0x0 || opcode == 0x1 || opcode == 0x2) {
            fragmented = fragmented || !fin;
            payload += data;
            if (fin) {
                (void)fragmented;
                return true;
            }
            continue;
        }
        return false;  // unknown opcode
    }
}

std::string ws_extract_header_ci(const std::string &req, const std::string &header_name)
{
    std::string lower_req = req;
    std::string lower_hdr = header_name;
    for (char &c : lower_req) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    for (char &c : lower_hdr) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    const std::string marker = "\r\n" + lower_hdr + ":";
    const auto pos = lower_req.find(marker);
    if (pos == std::string::npos) {
        return {};
    }
    auto start = pos + marker.size();
    while (start < req.size() && (req[start] == ' ' || req[start] == '\t')) {
        ++start;
    }
    const auto end = req.find("\r\n", start);
    if (end == std::string::npos) {
        return {};
    }
    return req.substr(start, end - start);
}

std::string ws_extract_api_key(const std::string &req)
{
    const std::string auth = ws_extract_header_ci(req, "authorization");
    const std::string prefix = "Bearer ";
    if (auth.size() > prefix.size() && auth.rfind(prefix, 0) == 0) {
        return auth.substr(prefix.size());
    }
    const std::string xkey = ws_extract_header_ci(req, "x-api-key");
    if (!xkey.empty()) {
        return xkey;
    }
    const auto line_end = req.find("\r\n");
    const std::string line = line_end == std::string::npos ? req : req.substr(0, line_end);
    const auto qpos = line.find("api_key=");
    if (qpos != std::string::npos) {
        const auto start = qpos + 8;
        const auto stop = line.find_first_of("& ", start);
        return stop == std::string::npos ? line.substr(start) : line.substr(start, stop - start);
    }
    return {};
}

template <typename AuthFn>
bool ws_handshake(ws_sock_t fd, AuthFn &&auth_ok, std::string &out_api_key)
{
    // Read HTTP headers (cap 16 KiB).
    std::string req;
    req.reserve(4096);
    char buf[1024];
    while (req.find("\r\n\r\n") == std::string::npos && req.size() < 16384) {
#if defined(_WIN32)
        const int n = recv(fd, buf, sizeof(buf), 0);
#else
        const ssize_t n = recv(fd, buf, sizeof(buf), 0);
#endif
        if (n <= 0) {
            return false;
        }
        req.append(buf, static_cast<size_t>(n));
    }
    if (req.find("\r\n\r\n") == std::string::npos) {
        return false;
    }
    // Only upgrade GETs on any path (the WS endpoint is the port itself).
    if (req.rfind("GET ", 0) != 0 || req.find("Upgrade:") == std::string::npos ||
        req.find("websocket") == std::string::npos) {
        const char *bad = "HTTP/1.1 400 Bad Request\r\nContent-Length: 0\r\n\r\n";
        ws_send_raw(fd, bad, std::strlen(bad));
        return false;
    }
    out_api_key = ws_extract_api_key(req);
    if (!auth_ok(out_api_key)) {
        const char *unauth = "HTTP/1.1 401 Unauthorized\r\nWWW-Authenticate: Bearer\r\nContent-Length: 0\r\n\r\n";
        ws_send_raw(fd, unauth, std::strlen(unauth));
        return false;
    }
    std::string key;
    const std::string kMarker = "Sec-WebSocket-Key:";
    const auto kpos = req.find(kMarker);
    if (kpos != std::string::npos) {
        auto start = kpos + kMarker.size();
        while (start < req.size() && (req[start] == ' ' || req[start] == '\t')) {
            ++start;
        }
        auto end = req.find("\r\n", start);
        if (end != std::string::npos) {
            key = req.substr(start, end - start);
        }
    }
    if (key.empty()) {
        const char *bad = "HTTP/1.1 400 Bad Request\r\nContent-Length: 0\r\n\r\n";
        ws_send_raw(fd, bad, std::strlen(bad));
        return false;
    }
    Sha1 sha;
    sha.update(reinterpret_cast<const uint8_t *>(key.data()), key.size());
    sha.update(reinterpret_cast<const uint8_t *>(kWsGuid), sizeof(kWsGuid) - 1);
    const auto digest = sha.final();
    const std::string accept = base64_encode(digest.data(), digest.size());

    const std::string resp = "HTTP/1.1 101 Switching Protocols\r\n"
                             "Upgrade: websocket\r\n"
                             "Connection: Upgrade\r\n"
                             "Sec-WebSocket-Accept: " +
                             accept + "\r\n\r\n";
    return ws_send_raw(fd, resp.data(), resp.size());
}

}  // namespace

void Server::ws_listener_loop()
{
#if defined(_WIN32)
    WSADATA wsa;
    if (WSAStartup(MAKEWORD(2, 2), &wsa) != 0) {
        spdlog::error("WS listener: WSAStartup failed");
        return;
    }
#endif

    while (!stop_requested_.load()) {
        ws_sock_t listen_fd = socket(AF_INET, SOCK_STREAM, 0);
        if (listen_fd == kWsInvalid) {
            std::this_thread::sleep_for(std::chrono::seconds(1));
            continue;
        }
        int one = 1;
        setsockopt(listen_fd, SOL_SOCKET, SO_REUSEADDR, reinterpret_cast<const char *>(&one), sizeof(one));

        sockaddr_in addr{};
        addr.sin_family = AF_INET;
        addr.sin_port = htons(config_.ws_port);
        if (inet_pton(AF_INET, host_.c_str(), &addr.sin_addr) != 1) {
            addr.sin_addr.s_addr = htonl(INADDR_ANY);
        }
        if (bind(listen_fd, reinterpret_cast<sockaddr *>(&addr), sizeof(addr)) != 0 ||
            listen(listen_fd, 16) != 0) {
            spdlog::error("WS listener: bind/listen failed on {}:{} (error {})", host_, config_.ws_port,
                          ws_last_error());
            ws_close_sock(listen_fd);
            return;
        }
        ws_listen_fd_.store(static_cast<int>(listen_fd));
        spdlog::info("WebSocket endpoint listening on {}:{}", host_, config_.ws_port);

        // select() with a timeout keeps the loop responsive to stop()
        // without closing the listen socket from under a blocking accept().
        while (!stop_requested_.load()) {
            fd_set rfds;
            FD_ZERO(&rfds);
            FD_SET(listen_fd, &rfds);
            timeval tv{0, 200000};  // 200 ms
            const int ready = select(static_cast<int>(listen_fd) + 1, &rfds, nullptr, nullptr, &tv);
            if (ready <= 0) {
                continue;  // timeout or transient error; re-check stop flag
            }
            ws_sock_t client = accept(listen_fd, nullptr, nullptr);
            if (client == kWsInvalid) {
                if (stop_requested_.load()) {
                    break;
                }
                continue;
            }
            std::thread([this, client] { handle_ws_connection(static_cast<int>(client)); }).detach();
        }
        ws_listen_fd_.store(-1);
        ws_close_sock(listen_fd);
        break;  // stop requested
    }

#if defined(_WIN32)
    WSACleanup();
#endif
}

void Server::handle_ws_connection(int client_fd)
{
    const ws_sock_t fd = static_cast<ws_sock_t>(client_fd);
    std::string api_key;
    if (!ws_handshake(fd, [this](const std::string &k) { return check_api_key_value(k); }, api_key)) {
        ws_close_sock(fd);
        return;
    }
    const std::string rate_key =
        !api_key.empty() ? ("ws_key:" + api_key) : ("ws_fd:" + std::to_string(static_cast<uint64_t>(fd)));

    std::string payload;
    bool closed = false;
    while (!stop_requested_.load() && !closed &&
           ws_recv_message(fd, payload, closed)) {
        if (payload.empty()) {
            continue;
        }
        handle_ws_request(static_cast<uintptr_t>(fd), payload, rate_key);
        payload.clear();
    }
    ws_close_sock(fd);
}

void Server::handle_ws_request(uintptr_t client_fd, const std::string &body_str, const std::string &rate_key)
{
    const ws_sock_t fd = static_cast<ws_sock_t>(client_fd);
    if (rate_limiter_) {
        const auto rl = rate_limiter_->consume(rate_key);
        if (!rl.allowed) {
            metrics_->on_rate_limited();
            ws_send_frame(fd, 0x1,
                          "{\"error\":{\"message\":\"Rate limit exceeded\",\"type\":\"rate_limit_error\",\"code\":\"rate_limit_exceeded\"}}");
            return;
        }
    }
    nlohmann::json body;
    try {
        body = nlohmann::json::parse(body_str);
    }
    catch (const std::exception &) {
        ws_send_frame(fd, 0x1, "{\"error\":{\"message\":\"Invalid JSON\"}}");
        return;
    }

    bool types_ok = true;
    const auto messages_it = body.find("messages");
    if (messages_it != body.end() && !messages_it->is_null() && !messages_it->is_array()) {
        types_ok = false;
    }
    const auto messages = ws_field_or(body, "messages", nlohmann::json::array(), types_ok);
    const std::string prompt_field = ws_field_or(body, "prompt", std::string(), types_ok);
    std::string requested_model = ws_field_or(body, "model", model_name(), types_ok);
    const float temp = ws_field_or(body, "temperature", config_.default_temperature, types_ok);
    const int top_k = ws_field_or(body, "top_k", config_.default_top_k, types_ok);
    const float top_p = ws_field_or(body, "top_p", config_.default_top_p, types_ok);
    const size_t max_new_raw =
        ws_field_or(body, "max_tokens", ws_field_or(body, "max_new_tokens", config_.max_new_tokens, types_ok), types_ok);
    const std::vector<std::string> stop = parse_stop_field(body, types_ok);
    const uint64_t seed_field = ws_field_or(body, "seed", 0ULL, types_ok);
    const bool has_messages = messages.is_array() && !messages.empty();
    if (!types_ok || (!has_messages && prompt_field.empty())) {
        ws_send_frame(fd, 0x1, "{\"error\":{\"message\":\"invalid request\"}}");
        return;
    }
    size_t max_new = std::min(max_new_raw, static_cast<size_t>(kWsMaxNewTokens));
    if (requested_model.empty()) {
        requested_model = model_name();
    }

    // Resolve model + chat format (same rule as the HTTP path).
    bool is_chatml = false;
    {
        std::lock_guard<std::mutex> lock(inference_mutex_);
        if (LoadedModel *lm = find_model(requested_model)) {
            if (lm->tokenizer) {
                is_chatml = lm->tokenizer->get_id("<|im_start|>") != BPETokenizer::UNK_ID;
            }
        } else if (models_.empty() && requested_model == model_name_) {
            // fallback path, same as HTTP
        } else {
            ws_send_frame(fd, 0x1,
                          nlohmann::json{{"error",
                                          {{"message", "model not found: " + requested_model},
                                           {"type", "invalid_request_error"}}}}
                              .dump());
            return;
        }
    }

    const std::string prompt = build_chat_prompt(body, is_chatml);
    const std::string req_id =
        "chatcmpl-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count());
    const uint64_t seed = seed_field != 0 ? seed_field : std::random_device{}();
    infer::Sampler sampler(temp, top_k, top_p, seed);

    // DataSink adapter: each SSE chunk stream_* writes becomes one WS
    // text message, preserving the OpenAI streaming payload format.
    std::atomic<bool> sink_alive{true};
    httplib::DataSink sink;
    sink.write = [fd, &sink_alive](const char *data, size_t len) -> bool {
        if (!sink_alive.load()) {
            return false;
        }
        return ws_send_frame(fd, 0x1, std::string(data, len));
    };
    sink.is_writable = [&sink_alive]() { return sink_alive.load(); };

    std::unique_lock<std::mutex> lock(inference_mutex_);
    auto t_start = std::chrono::steady_clock::now();
    metrics_->on_request_start();
    try {
        LoadedModel *lm = find_model(requested_model);
        std::shared_ptr<GenSlot> slot;
        if (lm && lm->llama && lm->tokenizer && lm->kv_cache && lm->scheduler) {
            GenParams gp;
            gp.max_new_tokens = max_new;
            gp.temperature = temp;
            gp.top_k = top_k;
            gp.top_p = top_p;
            gp.seed = seed;
            gp.stop = stop;
            gp.prepend_bos = !is_chatml;
            gp.stream = true;
            gp.req_id = req_id;
            gp.model_name = requested_model;
            slot = lm->scheduler->submit(prompt, gp);
            if (!slot) throw std::runtime_error("generation queue is full");
        }
        if (slot) {
            // Batched path: consume outside inference_mutex_.
            lock.unlock();
            gen_slot_stream(slot, sink);
        } else if (lm && lm->llama && lm->tokenizer && lm->kv_cache) {
            stream_llama(*lm->llama, *lm->tokenizer, prompt, max_new, sampler, *lm->kv_cache, req_id,
                         requested_model, sink, metrics_.get(), &lm->cached_token_ids, !is_chatml, stop);
        } else if (lm && lm->transformer && lm->tokenizer) {
            stream_transformer(*lm->transformer, *lm->tokenizer, prompt, max_new, sampler, req_id,
                               requested_model, sink, metrics_.get());
        } else {
            stream_fallback(
                "Serius API is running without a loaded model. Load a model to get live completions.",
                req_id, requested_model, sink);
        }
    }
    catch (const std::exception &e) {
        sink_alive.store(false);
        ws_send_frame(fd, 0x1,
                      "data: " + nlohmann::json{{"error", e.what()}}.dump() + "\n\ndata: [DONE]\n\n");
    }
    catch (...) {
        sink_alive.store(false);
    }
    auto t_end = std::chrono::steady_clock::now();
    metrics_->on_request_end(std::chrono::duration<float>(t_end - t_start).count());
}

}  // namespace server
}  // namespace serius
