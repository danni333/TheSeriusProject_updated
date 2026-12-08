#pragma once

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <string>
#include <unordered_map>

namespace serius {
namespace server {

/// Thread-safe per-key token-bucket rate limiter.
/// Refills continuously at `rps` tokens/sec up to `burst` capacity.
class TokenBucketLimiter
{
   public:
    TokenBucketLimiter(double rps, size_t burst)
        : rps_(rps), burst_(burst > 0 ? burst : static_cast<size_t>(std::max(1.0, std::ceil(rps))))
    {
    }

    struct Result
    {
        bool allowed = true;
        size_t limit = 0;
        size_t remaining = 0;
        uint64_t retry_after_sec = 0;
    };

    Result consume(const std::string &key)
    {
        Result out;
        out.limit = burst_;
        if (rps_ <= 0.0) {
            out.remaining = burst_;
            return out;
        }

        const auto now = std::chrono::steady_clock::now();
        std::lock_guard<std::mutex> lock(mu_);

        // Opportunistic bound so arbitrary client IPs cannot grow the map unboundedly.
        if (buckets_.size() >= kMaxBuckets && buckets_.find(key) == buckets_.end()) {
            evict_stale_locked(now);
        }

        auto [it, inserted] = buckets_.try_emplace(key, Bucket{static_cast<double>(burst_), now});
        Bucket &b = it->second;
        if (!inserted) {
            const double elapsed = std::chrono::duration<double>(now - b.last).count();
            if (elapsed > 0.0) {
                b.tokens = std::min(static_cast<double>(burst_), b.tokens + elapsed * rps_);
            }
            b.last = now;
        }

        if (b.tokens >= 1.0) {
            b.tokens -= 1.0;
            out.allowed = true;
            out.remaining = static_cast<size_t>(std::floor(b.tokens));
        } else {
            out.allowed = false;
            out.remaining = 0;
            const double deficit = 1.0 - b.tokens;
            const double wait_sec = deficit / rps_;
            out.retry_after_sec = static_cast<uint64_t>(std::max(1.0, std::ceil(wait_sec)));
        }
        return out;
    }

   private:
    struct Bucket
    {
        double tokens = 0.0;
        std::chrono::steady_clock::time_point last{};
    };

    void evict_stale_locked(std::chrono::steady_clock::time_point now)
    {
        const double full_refill_sec = static_cast<double>(burst_) / rps_;
        for (auto it = buckets_.begin(); it != buckets_.end();) {
            const double idle = std::chrono::duration<double>(now - it->second.last).count();
            if (idle >= full_refill_sec) {
                it = buckets_.erase(it);
            } else {
                ++it;
            }
        }
        if (buckets_.size() >= kMaxBuckets) {
            buckets_.clear();
        }
    }

    static constexpr size_t kMaxBuckets = 4096;
    double rps_;
    size_t burst_;
    std::mutex mu_;
    std::unordered_map<std::string, Bucket> buckets_;
};

}  // namespace server
}  // namespace serius
