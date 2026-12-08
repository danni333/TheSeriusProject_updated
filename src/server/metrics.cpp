#include "metrics.h"

#include <sstream>

namespace serius {
namespace server {

void InferenceMetrics::on_request_start()
{
    ++requests_total_;
    ++active_requests_;
}

void InferenceMetrics::on_request_end(float /*duration_s*/)
{
    --active_requests_;
}

void InferenceMetrics::on_token_generated(float /*latency_ms*/)
{
    ++tokens_generated_;
}

void InferenceMetrics::add_scheduler_waiting(int delta)
{
    scheduler_waiting_slots_.fetch_add(delta, std::memory_order_relaxed);
}

void InferenceMetrics::add_scheduler_running(int delta)
{
    scheduler_running_slots_.fetch_add(delta, std::memory_order_relaxed);
}

void InferenceMetrics::on_request_cancelled()
{
    ++requests_cancelled_total_;
}

void InferenceMetrics::on_request_timed_out()
{
    ++requests_timed_out_total_;
}

void InferenceMetrics::on_request_rejected()
{
    ++requests_rejected_total_;
}

void InferenceMetrics::on_rate_limited()
{
    ++requests_rate_limited_total_;
}

std::string InferenceMetrics::prometheus_text() const
{
    std::ostringstream oss;
    oss << "# HELP llm_requests_total Total number of inference requests\n";
    oss << "# TYPE llm_requests_total counter\n";
    oss << "llm_requests_total " << requests_total_.load(std::memory_order_relaxed) << "\n";
    oss << "# HELP llm_tokens_generated_total Total number of generated tokens\n";
    oss << "# TYPE llm_tokens_generated_total counter\n";
    oss << "llm_tokens_generated_total " << tokens_generated_.load(std::memory_order_relaxed) << "\n";
    oss << "# HELP llm_active_requests Number of currently active requests\n";
    oss << "# TYPE llm_active_requests gauge\n";
    oss << "llm_active_requests " << active_requests_.load(std::memory_order_relaxed) << "\n";
    oss << "# HELP llm_scheduler_running_slots Active slots in continuous-batching schedulers\n";
    oss << "# TYPE llm_scheduler_running_slots gauge\n";
    oss << "llm_scheduler_running_slots " << scheduler_running_slots_.load(std::memory_order_relaxed) << "\n";
    oss << "# HELP llm_scheduler_waiting_slots Queued waiting slots in continuous-batching schedulers\n";
    oss << "# TYPE llm_scheduler_waiting_slots gauge\n";
    oss << "llm_scheduler_waiting_slots " << scheduler_waiting_slots_.load(std::memory_order_relaxed) << "\n";
    oss << "# HELP llm_requests_cancelled_total Cancelled generation requests\n";
    oss << "# TYPE llm_requests_cancelled_total counter\n";
    oss << "llm_requests_cancelled_total " << requests_cancelled_total_.load(std::memory_order_relaxed) << "\n";
    oss << "# HELP llm_requests_timed_out_total Timed-out generation requests\n";
    oss << "# TYPE llm_requests_timed_out_total counter\n";
    oss << "llm_requests_timed_out_total " << requests_timed_out_total_.load(std::memory_order_relaxed) << "\n";
    oss << "# HELP llm_requests_rejected_total Rejected requests due to full generation queue\n";
    oss << "# TYPE llm_requests_rejected_total counter\n";
    oss << "llm_requests_rejected_total " << requests_rejected_total_.load(std::memory_order_relaxed) << "\n";
    oss << "# HELP llm_requests_rate_limited_total Requests rejected by HTTP/WS rate limiter\n";
    oss << "# TYPE llm_requests_rate_limited_total counter\n";
    oss << "llm_requests_rate_limited_total " << requests_rate_limited_total_.load(std::memory_order_relaxed) << "\n";
    return oss.str();
}

}  // namespace server
}  // namespace serius
