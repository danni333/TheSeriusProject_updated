#include "sampler.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <numeric>
#include <unordered_map>

#ifdef SERIUS_USE_CUDA
#include "../hal/fused_kernels.h"
#endif

namespace serius {
namespace infer {

Sampler::Sampler(float temperature, int top_k, float top_p, uint64_t seed)
    : temperature_(temperature), top_k_(top_k), top_p_(top_p), rng_(static_cast<std::mt19937::result_type>(seed))
{
}

int Sampler::sample(const core::Tensor &logits) const
{
    return sample(logits, {}, 1.0f);
}

int Sampler::sample(const core::Tensor &logits, const std::vector<int> &recent_tokens, float repetition_penalty) const
{
    size_t vocab_size = logits.shape().back();
    const float *ptr = logits.data();
    if (ptr == nullptr) {
        return 0;
    }
    if (logits.ndim() == 2) {
        size_t seq_len = logits.shape()[0];
        ptr += (seq_len - 1) * vocab_size;
    }

    const bool need_penalty = repetition_penalty > 1.0f && !recent_tokens.empty();
    thread_local std::vector<float> work_storage;
    const float *work = ptr;
    if (need_penalty) {
        work_storage.assign(ptr, ptr + vocab_size);
        for (int tid : recent_tokens) {
            if (tid >= 0 && static_cast<size_t>(tid) < vocab_size) {
                if (work_storage[tid] > 0.0f) {
                    work_storage[tid] /= repetition_penalty;
                } else {
                    work_storage[tid] *= repetition_penalty;
                }
            }
        }
        work = work_storage.data();
    }

    if (temperature_ <= 0.0f) {
        return static_cast<int>(std::max_element(work, work + vocab_size) - work);
    }

    int k = (top_k_ > 0) ? static_cast<int>(std::min(static_cast<size_t>(top_k_), vocab_size))
                         : static_cast<int>(vocab_size);

    // Pack (order-preserving logit key << 32) | index into uint64: integer
    // nth_element over 8-byte keys is ~2-3x faster than pair<float,size_t>.
    // key = float_bits ^ (sign ? ~0 : 0x80000000) preserves float ordering.
    // Temperature scaling is monotonic, so top-k is selected on the RAW
    // logits and the temperature is applied only to the k survivors —
    // identical probabilities, ~vocab_size fewer multiplies per token.
    auto fkey = [](float f) -> uint32_t {
        uint32_t b;
        std::memcpy(&b, &f, sizeof(b));
        return b ^ (0x80000000u | (0u - (b >> 31)));
    };
    auto keyf = [](uint32_t k) -> float {
        const uint32_t b = k ^ ((k & 0x80000000u) ? 0x80000000u : 0xFFFFFFFFu);
        float f;
        std::memcpy(&f, &b, sizeof(f));
        return f;
    };

    thread_local std::vector<uint64_t> keys;
    keys.resize(vocab_size);  // persistent: avoids ~400KB of page faults per token
    for (size_t i = 0; i < vocab_size; ++i) {
        keys[i] = (static_cast<uint64_t>(fkey(work[i])) << 32) | i;
    }

    auto cmp_desc = [](uint64_t a, uint64_t b) { return a > b; };

    if (static_cast<size_t>(k) < keys.size()) {
        std::nth_element(keys.begin(), keys.begin() + k, keys.end(), cmp_desc);
        std::sort(keys.begin(), keys.begin() + k, cmp_desc);
        keys.resize(static_cast<size_t>(k));
    } else {
        std::sort(keys.begin(), keys.end(), cmp_desc);
    }

    const size_t nk = keys.size();
    thread_local std::vector<float> probs;
    probs.resize(nk);
    const float inv_t = 1.0f / temperature_;
    const float max_val = nk > 0 ? keyf(static_cast<uint32_t>(keys[0] >> 32)) * inv_t : 0.0f;
    for (size_t i = 0; i < nk; ++i) {
        probs[i] = std::exp(keyf(static_cast<uint32_t>(keys[i] >> 32)) * inv_t - max_val);
    }
    float sum = std::accumulate(probs.begin(), probs.end(), 0.f);
    if (sum > 0.f) {
        for (float &p : probs) {
            p /= sum;
        }
    }
    if (top_p_ > 0.f && top_p_ < 1.f) {
        float cum = 0.f;
        size_t n = 0;
        for (size_t i = 0; i < probs.size(); ++i) {
            cum += probs[i];
            n = i + 1;
            if (cum >= top_p_) {
                break;
            }
        }
        probs.resize(n);
        sum = std::accumulate(probs.begin(), probs.end(), 0.f);
        if (sum > 0.f) {
            for (float &p : probs) {
                p /= sum;
            }
        }
    }
    std::discrete_distribution<size_t> dist(probs.begin(), probs.end());
    size_t chosen = dist(rng_);
    return static_cast<int>(keys[chosen] & 0xFFFFFFFFull);
}

int Sampler::sample_from_candidates(const std::vector<int> &cand_idx, const std::vector<float> &cand_logits,
                                    const std::vector<int> &recent_tokens, float repetition_penalty) const
{
    const size_t nc = cand_idx.size();
    if (nc == 0 || cand_logits.size() < nc) {
        return -1;
    }

    // Repetition penalty: identical semantics to sample() — each occurrence
    // of a token id in recent_tokens re-applies the penalty to its logit.
    // thread_local scratch: these buffers are rebuilt every decode token.
    thread_local std::vector<float> penalized;
    penalized.resize(nc);
    if (repetition_penalty > 1.0f && !recent_tokens.empty()) {
        std::unordered_map<int, int> counts;
        for (int tid : recent_tokens) {
            if (tid >= 0) {
                ++counts[tid];
            }
        }
        for (size_t i = 0; i < nc; ++i) {
            float v = cand_logits[i];
            auto it = counts.find(cand_idx[i]);
            if (it != counts.end()) {
                for (int r = 0; r < it->second; ++r) {
                    v = (v > 0.0f) ? v / repetition_penalty : v * repetition_penalty;
                }
            }
            penalized[i] = v;
        }
    } else {
        for (size_t i = 0; i < nc; ++i) {
            penalized[i] = cand_logits[i];
        }
    }
    return sample_from_penalized(cand_idx, penalized);
}

int Sampler::sample_from_candidates_dense(const std::vector<int> &cand_idx, const std::vector<float> &cand_logits,
                                          const int *token_counts, size_t counts_size, float repetition_penalty) const
{
    const size_t nc = cand_idx.size();
    if (nc == 0 || cand_logits.size() < nc || token_counts == nullptr) {
        return -1;
    }

    thread_local std::vector<float> penalized;
    penalized.resize(nc);
    if (repetition_penalty > 1.0f) {
        for (size_t i = 0; i < nc; ++i) {
            const int id = cand_idx[i];
            int cnt = (id >= 0 && static_cast<size_t>(id) < counts_size) ? token_counts[id] : 0;
            float v = cand_logits[i];
            // cnt applications of the penalty; cnt is almost always 0 or 1.
            while (cnt-- > 0) {
                v = (v > 0.0f) ? v / repetition_penalty : v * repetition_penalty;
            }
            penalized[i] = v;
        }
    } else {
        for (size_t i = 0; i < nc; ++i) {
            penalized[i] = cand_logits[i];
        }
    }
    return sample_from_penalized(cand_idx, penalized);
}

int Sampler::sample_from_penalized(const std::vector<int> &cand_idx, const std::vector<float> &penalized) const
{
    const size_t nc = cand_idx.size();
    if (nc == 0) {
        return -1;
    }

    if (temperature_ <= 0.0f) {
        size_t best = 0;
        for (size_t i = 1; i < nc; ++i) {
            if (penalized[i] > penalized[best]) {
                best = i;
            }
        }
        return cand_idx[best];
    }

    int k = (top_k_ > 0) ? static_cast<int>(std::min(static_cast<size_t>(top_k_), nc)) : static_cast<int>(nc);

    auto fkey = [](float f) -> uint32_t {
        uint32_t b;
        std::memcpy(&b, &f, sizeof(b));
        return b ^ (0x80000000u | (0u - (b >> 31)));
    };
    auto keyf = [](uint32_t k) -> float {
        const uint32_t b = k ^ ((k & 0x80000000u) ? 0x80000000u : 0xFFFFFFFFu);
        float f;
        std::memcpy(&f, &b, sizeof(f));
        return f;
    };

    thread_local std::vector<uint64_t> keys;
    keys.resize(nc);
    for (size_t i = 0; i < nc; ++i) {
        keys[i] = (static_cast<uint64_t>(fkey(penalized[i])) << 32) | i;
    }
    auto cmp_desc = [](uint64_t a, uint64_t b) { return a > b; };
    if (static_cast<size_t>(k) < keys.size()) {
        std::nth_element(keys.begin(), keys.begin() + k, keys.end(), cmp_desc);
        std::sort(keys.begin(), keys.begin() + k, cmp_desc);
        keys.resize(static_cast<size_t>(k));
    } else {
        std::sort(keys.begin(), keys.end(), cmp_desc);
    }

    const size_t nk = keys.size();
    thread_local std::vector<float> probs;
    probs.resize(nk);
    const float inv_t = 1.0f / temperature_;
    const float max_val = nk > 0 ? keyf(static_cast<uint32_t>(keys[0] >> 32)) * inv_t : 0.0f;
    for (size_t i = 0; i < nk; ++i) {
        probs[i] = std::exp(keyf(static_cast<uint32_t>(keys[i] >> 32)) * inv_t - max_val);
    }
    float sum = std::accumulate(probs.begin(), probs.end(), 0.f);
    if (sum > 0.f) {
        for (float &p : probs) {
            p /= sum;
        }
    }
    if (top_p_ > 0.f && top_p_ < 1.f) {
        float cum = 0.f;
        size_t n = 0;
        for (size_t i = 0; i < probs.size(); ++i) {
            cum += probs[i];
            n = i + 1;
            if (cum >= top_p_) {
                break;
            }
        }
        probs.resize(n);
        sum = std::accumulate(probs.begin(), probs.end(), 0.f);
        if (sum > 0.f) {
            for (float &p : probs) {
                p /= sum;
            }
        }
    }
    std::discrete_distribution<size_t> dist(probs.begin(), probs.end());
    const size_t chosen = dist(rng_);
    return cand_idx[keys[chosen] & 0xFFFFFFFFull];
}

int Sampler::sample_greedy(const core::Tensor &logits) const
{
    size_t vocab_size = logits.shape().back();
    const float *ptr = logits.data();
    if (ptr == nullptr) {
        return 0;
    }
    if (logits.ndim() == 2) {
        size_t seq_len = logits.shape()[0];
        ptr += (seq_len - 1) * vocab_size;
    }
    return static_cast<int>(std::max_element(ptr, ptr + vocab_size) - ptr);
}

bool sample_gpu_candidates(const core::Tensor &logits, size_t row, const Sampler &sampler, int &out_id)
{
#ifdef SERIUS_USE_CUDA
    // Greedy decode needs only argmax — the GPU top-k + D2H round-trip costs
    // ~1-3 ms/token for zero benefit. Fall through to the host argmax.
    if (sampler.temperature() <= 0.0f) {
        return false;
    }
    const void *gp = logits.raw_data_gpu();
    if (gp == nullptr) {
        return false;
    }
    const size_t vs = logits.shape().back();
    const float *lgp = static_cast<const float *>(gp) + row * vs;

    thread_local std::vector<int> cidx;
    thread_local std::vector<float> cval;
    // Kernels overwrite the first `cnt` entries only — resize once, no memset.
    if (cidx.size() < 16384) {
        cidx.resize(16384);
    }
    if (cval.size() < 16384) {
        cval.resize(16384);
    }
    int cnt = hal::gpu_topk_raw_candidates(lgp, static_cast<int>(vs), 16384, 2048, cidx.data(), cval.data());
    if (cnt <= 0) {
        // Cooperative path unavailable/failed — iterative fallback.
        cnt = hal::topk_logits_f32(lgp, static_cast<int>(vs), 384, 16384, cidx.data(), cval.data());
        if (cnt <= 0) {
            return false;
        }
    }
    cidx.resize(static_cast<size_t>(cnt));
    cval.resize(static_cast<size_t>(cnt));

    static const std::vector<int> no_recent;
    const int t = sampler.sample_from_candidates(cidx, cval, no_recent, 1.0f);
    if (t < 0) {
        return false;
    }
    out_id = t;
    return true;
#else
    (void)logits;
    (void)row;
    (void)sampler;
    (void)out_id;
    return false;
#endif
}

}  // namespace infer
}  // namespace serius
