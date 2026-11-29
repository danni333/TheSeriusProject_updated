#include "worker.h"

#include <algorithm>
#include <chrono>
#include <thread>

#include "stress_runner.h"
#if defined(_MSC_VER)
#pragma warning(push)
#pragma warning(disable : 4702)
#endif
#include <httplib.h>
#if defined(_MSC_VER)
#pragma warning(pop)
#endif
#include <nlohmann/json.hpp>

namespace serius {
namespace stress {

StressWorker::StressWorker(const std::string &server_url, const std::string &prompt, int max_tokens,
                           const std::string &model_name, const std::string &endpoint, int timeout_seconds,
                           int interval_ms, bool stream)
    : server_url_(server_url),
      prompt_(prompt),
      max_tokens_(max_tokens),
      model_name_(model_name),
      endpoint_(endpoint),
      timeout_seconds_(timeout_seconds),
      interval_ms_(interval_ms),
      stream_(stream)
{
}

void StressWorker::run(std::atomic<bool> &running, StressResult &result, std::mutex &mtx)
{
    while (running) {
        float latency_ms = 0.0f;
        float ttft_ms = 0.0f;
        int completion_tokens = 0;
        bool success = send_request(latency_ms, completion_tokens, ttft_ms);

        {
            std::lock_guard<std::mutex> lock(mtx);
            result.total_requests++;
            if (success) {
                result.latencies_ms.push_back(latency_ms);
                result.total_tokens += static_cast<size_t>(completion_tokens);
                if (stream_ && ttft_ms > 0.0f) {
                    result.ttft_ms.push_back(ttft_ms);
                }
            } else {
                result.total_errors++;
            }
        }

        // Delay between requests; a 0 interval still yields the thread.
        if (interval_ms_ > 0) {
            std::this_thread::sleep_for(std::chrono::milliseconds(interval_ms_));
        } else {
            std::this_thread::yield();
        }
    }
}

bool StressWorker::send_request(float &latency_ms, int &completion_tokens, float &ttft_ms)
{
    httplib::Client cli(server_url_);
    cli.set_connection_timeout(timeout_seconds_);
    cli.set_read_timeout(timeout_seconds_);

    nlohmann::json body;
    body["model"] = model_name_;
    body["messages"] = {{{"role", "user"}, {"content", prompt_}}};
    body["max_tokens"] = max_tokens_;
    body["stream"] = stream_;

    const std::string payload = body.dump();
    ttft_ms = 0.0f;
    auto start = std::chrono::steady_clock::now();

    httplib::Result res;
    std::string sse_body;
    bool got_first_token = false;

    if (stream_) {
        // ContentReceiver fires per chunked read: the first SSE chunk carrying
        // a "content" field marks time-to-first-token; the full body is also
        // accumulated for token counting after the response completes.
        httplib::ContentReceiver receiver = [&](const char *data, size_t len) {
            sse_body.append(data, len);
            if (!got_first_token && sse_body.find("\"content\"") != std::string::npos) {
                got_first_token = true;
                ttft_ms = std::chrono::duration<float, std::milli>(
                              std::chrono::steady_clock::now() - start)
                              .count();
            }
            return true;
        };
        httplib::ContentProvider provider = [&](size_t offset, size_t length,
                                                 httplib::DataSink &sink) {
            const size_t remaining = payload.size() - offset;
            const size_t n = std::min(remaining, length);
            if (n == 0) {
                sink.done();
                return true;
            }
            return sink.write(payload.data() + offset, n);
        };
        res = cli.Post(endpoint_, payload.size(), provider, "application/json", receiver);
    } else {
        res = cli.Post(endpoint_, payload, "application/json");
    }

    auto end = std::chrono::steady_clock::now();

    latency_ms = std::chrono::duration<float, std::milli>(end - start).count();
    completion_tokens = 0;
    if (!got_first_token) {
        ttft_ms = 0.0f;
    }

    if (!res || res->status != 200) {
        return false;
    }
    try {
        if (stream_) {
            // SSE body: count content-bearing chunks as a token proxy (the
            // stream does not carry a usage object). Each emitted token
            // produces one "delta":{"content":...} chunk.
            size_t pos = 0;
            while ((pos = sse_body.find("\"content\"", pos)) != std::string::npos) {
                ++completion_tokens;
                pos += 9;
            }
        } else {
            const auto j = nlohmann::json::parse(res->body);
            completion_tokens = j.value("usage", nlohmann::json::object()).value("completion_tokens", 0);
        }
    }
    catch (...) {
    }
    return true;
}

}  // namespace stress
}  // namespace serius
