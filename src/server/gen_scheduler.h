#pragma once

// Continuous-batching generation scheduler for LLaMA models.
//
// One scheduler per LoadedModel. Requests are submitted with an encoded
// prompt; the scheduler thread owns ALL inference for that model (no
// inference_mutex_ during generation): it prefills waiting slots one per
// iteration, then decode-steps every active slot together through
// infer::llama_decode_batch with a dedicated infer::KVCache per slot.
//
// Consumers never touch the model: streaming callers drain a per-slot
// queue of ready SSE chunk strings; non-streaming callers wait for the
// final GenerationResult. Decode graphs stay enabled: single-slot steps
// (m==1) go through the CUDA-graph path, multi-slot steps use the fused
// Mx1 kernels — see infer::llama_decode_batch.

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "../infer/json_grammar.h"
#include "../infer/llama_inference.h"
#include "../infer/sampler.h"
#include "../tokenizer/bpe.h"
#include "server_internal.h"

namespace serius {
namespace model {
class LLaMAModel;
}

namespace server {

/// Everything a request needs to generate, captured at submit time.
struct GenParams
{
    size_t max_new_tokens = 0;
    float temperature = 1.0f;
    int top_k = 0;
    float top_p = 1.0f;
    uint64_t seed = 0;
    std::vector<std::string> stop;
    float frequency_penalty = 0.0f;
    float presence_penalty = 0.0f;
    int top_logprobs = -1;  // -1 = disabled
    bool prepend_bos = true;
    bool stream = false;
    bool include_usage = false;
    /// Per-request deadline in milliseconds (0 = use scheduler default / unlimited).
    uint64_t timeout_ms = 0;
    std::string req_id;
    std::string model_name;
    /// Optional JSON Schema for grammar-constrained decoding (null = off).
    nlohmann::json json_schema = nullptr;
    /// Choice index and [DONE] emission control for multi-choice (n > 1) streams.
    int choice_index = 0;
    bool emit_done = true;
};

/// Per-request generation state shared between scheduler and consumer.
struct GenSlot
{
    GenParams params;
    /// Prompt token ids (BOS already applied by the scheduler).
    std::vector<TokenId> prompt_ids;

    // --- consumer side -------------------------------------------------
    std::mutex mu;
    std::condition_variable cv;
    /// SSE chunk strings ready to write ("data: ...\n\n" each). Only
    /// populated for streaming requests.
    std::deque<std::string> chunks;
    /// Set when the slot reached a terminal state; result is valid then.
    bool done = false;
    GenerationResult result;
    /// Consumer-driven cancellation (client disconnect).
    std::atomic<bool> cancelled{false};

    void cancel() { cancelled.store(true); }
};

/// Scheduler for one LLaMAModel: admits up to max_batch slots, prefills
/// serially, decode-steps the active set together.
class LlamaGenScheduler
{
   public:
    LlamaGenScheduler(model::LLaMAModel &model, BPETokenizer &tokenizer, size_t max_batch, size_t max_waiting = 64,
                      InferenceMetrics *metrics = nullptr, uint64_t default_timeout_ms = 0);
    ~LlamaGenScheduler();

    LlamaGenScheduler(const LlamaGenScheduler &) = delete;
    LlamaGenScheduler &operator=(const LlamaGenScheduler &) = delete;

    /// Enqueue a generation. Returns the slot handle immediately; the
    /// consumer waits on slot->cv for chunks/done. Returns nullptr when
    /// the waiting queue is full or the scheduler is stopping.
    std::shared_ptr<GenSlot> submit(const std::string &prompt, const GenParams &params);

    /// Stop the scheduler thread and join it. Idempotent.
    void shutdown();

    size_t max_batch() const { return max_batch_; }
    size_t running_count() const;
    size_t waiting_count() const;

   private:
    struct Slot
    {
        std::shared_ptr<GenSlot> pub;
        std::unique_ptr<infer::KVCache> cache;
        infer::Sampler sampler;
        std::vector<float> tok_counts;  // penalty counts (prompt+generated)
        bool penalties_on = false;
        size_t vocab_size = 0;
        size_t pos = 0;  // next KV position to write
        size_t prompt_len = 0;
        size_t accepted = 0;          // generated tokens accepted so far
        int pending_id = -1;          // sampled token awaiting acceptance
        core::Tensor pending_logits;  // logits that produced pending_id
        int to_feed = -1;             // accepted token to feed this iteration
        /// Token ids whose KV is currently in `cache` (prompt + fed
        /// generated tokens). Invariant: size == layers[0].current_len.
        std::vector<TokenId> seq_ids;
        bool active = false;                                // past prefill, in decode rotation
        std::unique_ptr<ChatSseFormatter> fmt;              // SSE formatting (stream slots)
        std::vector<TokenLogprob> logprobs;                 // non-stream logprob entries
        std::unique_ptr<infer::JsonSchemaDecoder> grammar;  // json_schema constraint
        std::string text;                                   // accumulated output text
        bool stopped = false;
        std::string finish_reason;
        bool has_deadline = false;
        std::chrono::steady_clock::time_point deadline{};
        bool counted_waiting = false;
        bool counted_running = false;
    };

    void run();
    void admit_one(std::shared_ptr<Slot> s);  // prefill + enter decode rotation
    void decode_step();                       // one batched decode iteration
    void accept_token(Slot &s);               // accept pending_id -> text/to_feed/done
    void finish_slot(Slot &s, const std::string &reason);
    void push_chunk(Slot &s, const std::string &chunk);
    void set_slot_waiting(Slot &s, bool on);
    void set_slot_running(Slot &s, bool on);
    bool slot_expired(const Slot &s) const;

    /// Prefix KV reuse across requests: finished slots donate their KVCache
    /// (zero-copy move); admit_one takes the best-matching entry and lets
    /// prefill_llama continue from the shared prefix (chunked GPU path).
    /// Entries are single-use — a divergent request replaces the branch.
    struct PrefixEntry
    {
        std::vector<TokenId> ids;  // prompt + fed tokens held by `cache`
        std::unique_ptr<infer::KVCache> cache;
    };
    void store_prefix_entry(Slot &s);
    static size_t kv_cache_bytes(const infer::KVCache &cache);
    static size_t prefix_common_len(const std::vector<TokenId> &a, const std::vector<TokenId> &b);

    model::LLaMAModel &model_;
    BPETokenizer &tokenizer_;
    size_t max_batch_;
    size_t max_waiting_;
    InferenceMetrics *metrics_ = nullptr;
    uint64_t default_timeout_ms_ = 0;

    mutable std::mutex mu_;
    std::condition_variable cv_;
    std::deque<std::shared_ptr<Slot>> waiting_;
    std::vector<std::shared_ptr<Slot>> active_;
    bool stop_ = false;
    std::thread thread_;

    // Prefix cache state — scheduler thread only, no locking needed.
    std::deque<PrefixEntry> prefix_entries_;
    size_t prefix_bytes_ = 0;
    bool prefix_cache_on_ = true;
    size_t prefix_max_entries_ = 8;
    size_t prefix_max_bytes_ = 1ULL << 30;  // 1 GiB
};

/// Consumer helpers: block until the slot reaches its terminal state.
/// gen_slot_result returns the final GenerationResult (non-streaming),
/// cancelling and returning finish_reason="timeout" if `timeout_ms > 0` elapses;
/// gen_slot_stream writes each queued SSE payload to the sink and marks
/// the slot cancelled if the client goes away.
GenerationResult gen_slot_result(const std::shared_ptr<GenSlot> &slot, uint64_t timeout_ms = 0);
void gen_slot_stream(const std::shared_ptr<GenSlot> &slot, httplib::DataSink &sink, bool close_sink = true);

}  // namespace server
}  // namespace serius
