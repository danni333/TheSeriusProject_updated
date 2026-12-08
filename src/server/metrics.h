#pragma once

#include <atomic>
#include <string>

namespace serius {
namespace server {

/// Inference metrics exposed in Prometheus text format (no external prometheus-cpp dependency).
class InferenceMetrics
{
   public:
    InferenceMetrics() = default;

    void on_request_start();
    void on_request_end(float duration_s);
    void on_token_generated(float latency_ms);

    /// Continuous-batching scheduler gauges and terminal outcome counters.
    void add_scheduler_waiting(int delta);
    void add_scheduler_running(int delta);
    void on_request_cancelled();
    void on_request_timed_out();
    void on_request_rejected();
    void on_rate_limited();

    long long requests_total() const { return requests_total_.load(std::memory_order_relaxed); }
    long long tokens_generated() const { return tokens_generated_.load(std::memory_order_relaxed); }
    int active_requests() const { return active_requests_.load(std::memory_order_relaxed); }
    int scheduler_running() const { return scheduler_running_slots_.load(std::memory_order_relaxed); }
    int scheduler_waiting() const { return scheduler_waiting_slots_.load(std::memory_order_relaxed); }
    long long requests_cancelled() const { return requests_cancelled_total_.load(std::memory_order_relaxed); }
    long long requests_timed_out() const { return requests_timed_out_total_.load(std::memory_order_relaxed); }
    long long requests_rejected() const { return requests_rejected_total_.load(std::memory_order_relaxed); }
    long long requests_rate_limited() const { return requests_rate_limited_total_.load(std::memory_order_relaxed); }

    /// Export all metrics in Prometheus exposition format.
    std::string prometheus_text() const;

   private:
    std::atomic<long long> requests_total_{0};
    std::atomic<long long> tokens_generated_{0};
    std::atomic<int> active_requests_{0};
    std::atomic<int> scheduler_running_slots_{0};
    std::atomic<int> scheduler_waiting_slots_{0};
    std::atomic<long long> requests_cancelled_total_{0};
    std::atomic<long long> requests_timed_out_total_{0};
    std::atomic<long long> requests_rejected_total_{0};
    std::atomic<long long> requests_rate_limited_total_{0};
};

}  // namespace server
}  // namespace serius
