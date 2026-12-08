// Continuous-batching generation scheduler (F2).
//
// One scheduler thread owns ALL inference for its LLaMAModel. HTTP
// handlers submit GenSlots and consume chunks/results via per-slot
// mutex+cv — they never touch the model or inference_mutex_. Each loop
// iteration admits at most one waiting slot (serialized prefill), then
// decode-steps the whole active set: accept each slot's pending token,
// feed all accepted tokens through infer::llama_decode_batch with a
// dedicated infer::KVCache per slot, and sample the next token per slot.
//
// Semantics mirror generate_llama/stream_llama token-for-token: accept
// pending -> (stop checks, text, logprobs, penalties count) -> feed ->
// sample, just with M sequences interleaved.

#include "gen_scheduler.h"

#include <spdlog/spdlog.h>

#include <algorithm>
#include <cstdlib>
#include <stdexcept>

#include "../common/serius_check.h"
#include "server_internal.h"

namespace serius::server {

LlamaGenScheduler::LlamaGenScheduler(model::LLaMAModel &model, BPETokenizer &tokenizer, size_t max_batch,
                                     size_t max_waiting, InferenceMetrics *metrics, uint64_t default_timeout_ms)
    : model_(model),
      tokenizer_(tokenizer),
      max_batch_(max_batch == 0 ? 1 : max_batch),
      max_waiting_(max_waiting),
      metrics_(metrics),
      default_timeout_ms_(default_timeout_ms)
{
    // Decode graphs stay ENABLED for single-slot steps: llama_decode_batch
    // routes m==1 through llama_forward_single_token (CUDA graph, ~5x faster
    // than eager), while m>1 uses fused Mx1 / eager per-slot and never
    // touches graphs. The process-global graph context is recaptured only
    // when the lone active slot's cache changes — rare and cheap. Safety
    // for multi-model serving is handled by llama_decode_scheduler_enter:
    // with >=2 schedulers graphs_disabled() forces the eager path.
    // SERIUS_NO_GRAPH still force-disables via env.
    infer::llama_decode_scheduler_enter();
    // Prefix KV reuse: on by default; SERIUS_PREFIX_CACHE=0 disables,
    // SERIUS_PREFIX_CACHE_MAX overrides the entry cap.
    if (const char *e = std::getenv("SERIUS_PREFIX_CACHE"); e && e[0] == '0') {
        prefix_cache_on_ = false;
    }
    if (const char *e = std::getenv("SERIUS_PREFIX_CACHE_MAX"); e && e[0] != '\0') {
        prefix_max_entries_ = static_cast<size_t>(std::atoi(e));
    }
    thread_ = std::thread(&LlamaGenScheduler::run, this);
}

LlamaGenScheduler::~LlamaGenScheduler()
{
    shutdown();
    infer::llama_decode_scheduler_leave();
}

size_t LlamaGenScheduler::running_count() const
{
    std::lock_guard<std::mutex> lk(mu_);
    return active_.size();
}

size_t LlamaGenScheduler::waiting_count() const
{
    std::lock_guard<std::mutex> lk(mu_);
    return waiting_.size();
}

void LlamaGenScheduler::set_slot_waiting(Slot &s, bool on)
{
    if (s.counted_waiting != on) {
        s.counted_waiting = on;
        if (metrics_) metrics_->add_scheduler_waiting(on ? 1 : -1);
    }
}

void LlamaGenScheduler::set_slot_running(Slot &s, bool on)
{
    if (s.counted_running != on) {
        s.counted_running = on;
        if (metrics_) metrics_->add_scheduler_running(on ? 1 : -1);
    }
}

bool LlamaGenScheduler::slot_expired(const Slot &s) const
{
    return s.has_deadline && std::chrono::steady_clock::now() >= s.deadline;
}

std::shared_ptr<GenSlot> LlamaGenScheduler::submit(const std::string &prompt, const GenParams &params)
{
    std::lock_guard<std::mutex> lk(mu_);
    if (stop_ || waiting_.size() >= max_waiting_) {
        if (metrics_) metrics_->on_request_rejected();
        return nullptr;  // caller maps to 503
    }

    auto s = std::make_shared<Slot>();
    s->pub = std::make_shared<GenSlot>();
    s->pub->params = params;
    const uint64_t eff_timeout = params.timeout_ms > 0 ? params.timeout_ms : default_timeout_ms_;
    if (eff_timeout > 0) {
        s->has_deadline = true;
        s->deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(eff_timeout);
    }

    // Encode once here (tokenizer use is read-only and thread-safe).
    std::vector<TokenId> ids = tokenizer_.encode(prompt);
    if (params.prepend_bos && (ids.empty() || ids.front() != tokenizer_.bos_id()))
        ids.insert(ids.begin(), tokenizer_.bos_id());
    s->pub->prompt_ids = ids;

    if (params.stream) {
        s->fmt = std::make_unique<ChatSseFormatter>(params.req_id.empty() ? "chatcmpl-batch" : params.req_id,
                                                    params.model_name, params.stop, params.include_usage,
                                                    params.top_logprobs >= 0, params.choice_index, params.emit_done);
        push_chunk(*s, s->fmt->intro());
    }
    s->sampler = infer::Sampler(params.temperature, params.top_k, params.top_p, params.seed);
    s->penalties_on = params.frequency_penalty != 0.0f || params.presence_penalty != 0.0f;
    if (params.json_schema.is_object()) {
        s->grammar = infer::JsonSchemaDecoder::create(params.json_schema, tokenizer_);
    }

    set_slot_waiting(*s, true);
    waiting_.push_back(s);
    cv_.notify_one();
    return s->pub;
}

void LlamaGenScheduler::shutdown()
{
    {
        std::lock_guard<std::mutex> lk(mu_);
        stop_ = true;
    }
    cv_.notify_all();
    if (thread_.joinable()) thread_.join();

    // Unblock any consumer still waiting on unfinished slots.
    std::vector<std::shared_ptr<Slot>> rest;
    {
        std::lock_guard<std::mutex> lk(mu_);
        rest.insert(rest.end(), waiting_.begin(), waiting_.end());
        rest.insert(rest.end(), active_.begin(), active_.end());
        waiting_.clear();
        active_.clear();
    }
    for (auto &s : rest) finish_slot(*s, "length");
}

// ---------------------------------------------------------------------------
// Scheduler thread
// ---------------------------------------------------------------------------

void LlamaGenScheduler::run()
{
    try {
        for (;;) {
            bool have_work;
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_.wait(lk, [&] { return stop_ || !waiting_.empty() || !active_.empty(); });
                have_work = !waiting_.empty() || !active_.empty();
                if (stop_ && !have_work) break;
            }
            if (!have_work) continue;

            {
                std::shared_ptr<Slot> s;
                {
                    std::lock_guard<std::mutex> lk(mu_);
                    if (!waiting_.empty() && active_.size() < max_batch_) {
                        s = waiting_.front();
                        waiting_.pop_front();
                    }
                }
                if (s) {
                    set_slot_waiting(*s, false);
                    if (s->pub->cancelled.load(std::memory_order_relaxed)) {
                        finish_slot(*s, "cancelled");
                    } else if (slot_expired(*s)) {
                        finish_slot(*s, "timeout");
                    } else {
                        admit_one(s);
                    }
                    continue;
                }
            }
            decode_step();
        }
    }
    catch (const std::exception &) {
        // Catastrophic model failure: drain everything so handlers unblock.
        std::vector<std::shared_ptr<Slot>> rest;
        {
            std::lock_guard<std::mutex> lk(mu_);
            rest.insert(rest.end(), waiting_.begin(), waiting_.end());
            rest.insert(rest.end(), active_.begin(), active_.end());
            waiting_.clear();
            active_.clear();
        }
        for (auto &s : rest) {
            s->pub->result.finish_reason = "error";
            finish_slot(*s, "error");
        }
    }
}

/// Prefill the given slot and move it into the decode rotation.
void LlamaGenScheduler::admit_one(std::shared_ptr<Slot> s)
{
    Slot &slot = *s;
    const auto &p = slot.pub->params;
    slot.prompt_len = slot.pub->prompt_ids.size();
    if (p.max_new_tokens == 0) {
        finish_slot(slot, "length");
        return;
    }

    set_slot_running(slot, true);
    slot.cache = std::make_unique<infer::KVCache>();
    slot.pos = slot.prompt_len;
    slot.seq_ids = slot.pub->prompt_ids;
    const size_t vocab = model_.config().vocab_size;
    slot.tok_counts.assign(vocab, 0.0f);
    for (const TokenId id : slot.pub->prompt_ids)
        if (id >= 0 && static_cast<size_t>(id) < vocab) slot.tok_counts[static_cast<size_t>(id)] += 1.0f;

    // Prefix reuse: take the best-matching cached KV (single-use move —
    // the entry is consumed and re-stored extended at finish_slot).
    std::vector<TokenId> kv_ids;
    if (prefix_cache_on_ && !prefix_entries_.empty()) {
        constexpr size_t kMinPrefix = 32;
        size_t best = kMinPrefix - 1, best_i = prefix_entries_.size();
        for (size_t i = 0; i < prefix_entries_.size(); ++i) {
            const size_t p = prefix_common_len(slot.pub->prompt_ids, prefix_entries_[i].ids);
            if (p > best) {
                best = p;
                best_i = i;
            }
        }
        if (best_i != prefix_entries_.size()) {
            PrefixEntry &e = prefix_entries_[best_i];
            slot.cache = std::move(e.cache);
            kv_ids = std::move(e.ids);
            prefix_bytes_ -= kv_cache_bytes(*slot.cache);
            prefix_entries_.erase(prefix_entries_.begin() + static_cast<long>(best_i));
            if (std::getenv("SERIUS_SCHED_DEBUG")) {
                spdlog::warn("[sched] prefix reuse: {} tokens", best);
            }
        }
    }

    core::Tensor logits;
    try {
        logits = prefill_llama(model_, slot.pub->prompt_ids, *slot.cache, kv_ids.empty() ? nullptr : &kv_ids);
    }
    catch (...) {
        finish_slot(slot, "error");
        return;
    }
    slot.vocab_size = logits.shape().empty() ? vocab : logits.shape().back();

    const std::vector<float> *counts = slot.penalties_on ? &slot.tok_counts : nullptr;
    slot.pending_id =
        sample_next_token(slot.sampler, logits, counts, p.frequency_penalty, p.presence_penalty, slot.grammar.get());
    slot.pending_logits = std::move(logits);
    slot.active = true;
    if (std::getenv("SERIUS_SCHED_DEBUG")) {
        const auto &sh = slot.pending_logits.shape();
        const float *d = slot.pending_logits.data();
        float mx = -1e30f, mn = 1e30f;
        if (d) {
            const size_t n = slot.pending_logits.size();
            for (size_t i = 0; i < n; ++i) {
                mx = std::max(mx, d[i]);
                mn = std::min(mn, d[i]);
            }
        }
        spdlog::warn("[sched] admit id={} pending={} vocab={} shape=[{}] logits[{:.3f},{:.3f}] gpu={}",
                     slot.pub->prompt_ids.size(), slot.pending_id, slot.vocab_size, sh.empty() ? 0 : sh.back(), mn, mx,
                     slot.pending_logits.raw_data_gpu() != nullptr);
    }

    {
        std::lock_guard<std::mutex> lk(mu_);
        active_.push_back(s);
    }
}

void LlamaGenScheduler::decode_step()
{
    std::vector<std::shared_ptr<Slot>> act;
    {
        std::lock_guard<std::mutex> lk(mu_);
        act = active_;
    }
    if (act.empty()) return;

    // Phase A: accept each slot's pending token; collect feeds.
    std::vector<std::shared_ptr<Slot>> feed;
    std::vector<int> tokens;
    std::vector<size_t> poses;
    std::vector<infer::KVCache *> caches;
    for (auto &s : act) {
        if (s->pub->cancelled.load(std::memory_order_relaxed)) {
            finish_slot(*s, "cancelled");
            continue;
        }
        if (slot_expired(*s)) {
            finish_slot(*s, "timeout");
            continue;
        }
        if (s->pending_id < 0 || s->pub->done) continue;
        accept_token(*s);
        if (s->to_feed >= 0) {
            feed.push_back(s);
            tokens.push_back(s->to_feed);
            poses.push_back(s->pos);
            caches.push_back(s->cache.get());
            ++s->pos;
            s->to_feed = -1;
        }
    }

    // Phase B: one batched forward for every accepted token.
    if (!feed.empty()) {
        std::vector<core::Tensor> logits_batch;
        try {
            logits_batch = infer::llama_decode_batch(model_, tokens, poses, caches);
        }
        catch (...) {
            for (auto &s : feed) finish_slot(*s, "error");
            logits_batch.clear();
        }

        // Phase C: sample next token per slot.
        if (!logits_batch.empty()) {
            for (size_t i = 0; i < feed.size(); ++i) {
                auto &s = feed[i];
                s->seq_ids.push_back(static_cast<TokenId>(tokens[i]));
                const auto &p = s->pub->params;
                const std::vector<float> *counts = s->penalties_on ? &s->tok_counts : nullptr;
                s->pending_id = sample_next_token(s->sampler, logits_batch[i], counts, p.frequency_penalty,
                                                  p.presence_penalty, s->grammar.get());
                s->pending_logits = std::move(logits_batch[i]);
            }
        }
    }

    // Reap finished slots.
    {
        std::lock_guard<std::mutex> lk(mu_);
        active_.erase(std::remove_if(active_.begin(), active_.end(),
                                     [](const std::shared_ptr<Slot> &s) { return s->pub->done || !s->active; }),
                      active_.end());
    }
}

/// Accept the pending sampled token: stop checks, text/logprob accounting,
/// then either finish the slot or mark the token for feeding.
void LlamaGenScheduler::accept_token(Slot &s)
{
    const auto &p = s.pub->params;
    const int id = s.pending_id;
    const std::string tok_str = tokenizer_.decode({static_cast<TokenId>(id)});

    if (is_stop_token(tokenizer_, id, tok_str)) {
        finish_slot(s, "stop");
        return;
    }
    s.text += tok_str;
    ++s.accepted;
    if (s.grammar) {
        s.grammar->accept_text(tok_str);
    }
    if (metrics_) metrics_->on_token_generated(0.0f);

    // Logprob entry computed on the logits that produced this token.
    const TokenLogprob *lp = nullptr;
    TokenLogprob entry;
    if (p.top_logprobs >= 0) {
        entry = make_logprob_entry(s.pending_logits, id, p.top_logprobs, s.sampler.temperature(), tokenizer_);
        lp = &entry;
        if (!s.fmt) s.logprobs.push_back(entry);
    }

    if (s.fmt) {
        const std::string chunk = s.fmt->feed(tok_str, lp);
        if (!chunk.empty()) push_chunk(s, chunk);
        if (s.fmt->stopped()) {
            finish_slot(s, "stop");
            return;
        }
    } else if (!p.stop.empty()) {
        // Non-stream stop-sequence check: same windowed logic as
        // generate_llama.
        size_t max_stop = 0;
        for (const auto &x : p.stop) max_stop = std::max(max_stop, x.size());
        const size_t win = std::min(s.text.size(), tok_str.size() + max_stop);
        const size_t woff = s.text.size() - win;
        const size_t sp = find_stop_seq(s.text.substr(woff), p.stop);
        if (sp != std::string::npos) {
            s.text.resize(woff + sp);
            finish_slot(s, "stop");
            return;
        }
    }

    if (s.accepted >= p.max_new_tokens) {
        finish_slot(s, "length");
        return;
    }

    if (id >= 0 && static_cast<size_t>(id) < s.tok_counts.size()) s.tok_counts[static_cast<size_t>(id)] += 1.0f;
    s.to_feed = id;
    s.pending_id = -1;
}

/// Terminal state: fill GenerationResult, flush the SSE tail for stream
/// slots, mark done and wake the consumer.
void LlamaGenScheduler::finish_slot(Slot &s, const std::string &reason)
{
    if (s.stopped) return;
    set_slot_waiting(s, false);
    set_slot_running(s, false);
    if (metrics_) {
        if (reason == "cancelled") {
            metrics_->on_request_cancelled();
        } else if (reason == "timeout") {
            metrics_->on_request_timed_out();
        }
    }
    {
        std::lock_guard<std::mutex> lk(s.pub->mu);
        auto &r = s.pub->result;
        r.text = sanitize_utf8(s.text);
        r.prompt_tokens = s.prompt_len;
        r.completion_tokens = s.accepted;
        r.finish_reason = reason;
        if (!s.fmt) r.logprobs = std::move(s.logprobs);
        s.pub->done = true;
        if (s.fmt) {
            const std::string tail = s.fmt->finish(reason.c_str(), s.prompt_len);
            if (!tail.empty()) s.pub->chunks.push_back(tail);
        }
    }
    s.pub->cv.notify_all();
    s.active = false;
    s.stopped = true;
    s.finish_reason = reason;
    store_prefix_entry(s);
}

size_t LlamaGenScheduler::prefix_common_len(const std::vector<TokenId> &a, const std::vector<TokenId> &b)
{
    const size_t n = std::min(a.size(), b.size());
    size_t i = 0;
    while (i < n && a[i] == b[i]) {
        ++i;
    }
    return i;
}

size_t LlamaGenScheduler::kv_cache_bytes(const infer::KVCache &cache)
{
    // KV tensors are FP16 ([cap, kv_dim] per layer, k+v); k16/v16 vectors
    // are the CPU FP16 path. Approximation is fine — this only feeds the
    // soft byte cap.
    size_t bytes = 0;
    for (const auto &l : cache.layers) {
        bytes += (l.k.size() + l.v.size()) * 2 + (l.k16.size() + l.v16.size()) * 2;
    }
    return bytes;
}

/// Donate the slot's KVCache to the prefix cache for future requests.
/// Guards: enabled, non-empty cache, minimum length, and the invariant
/// current_len == seq_ids.size() (a failed/partial prefill or decode
/// error leaves them mismatched — such caches are dropped).
void LlamaGenScheduler::store_prefix_entry(Slot &s)
{
    if (!prefix_cache_on_ || !s.cache || s.cache->layers.empty() || s.seq_ids.size() < 32) {
        return;
    }
    if (s.cache->layers.front().current_len != s.seq_ids.size()) {
        return;
    }
    PrefixEntry e{std::move(s.seq_ids), std::move(s.cache)};
    prefix_bytes_ += kv_cache_bytes(*e.cache);
    prefix_entries_.push_back(std::move(e));
    while (prefix_entries_.size() > prefix_max_entries_ ||
           (prefix_max_bytes_ > 0 && prefix_bytes_ > prefix_max_bytes_)) {
        if (prefix_entries_.empty()) break;
        prefix_bytes_ -= kv_cache_bytes(*prefix_entries_.front().cache);
        prefix_entries_.pop_front();
    }
}

void LlamaGenScheduler::push_chunk(Slot &s, const std::string &chunk)
{
    {
        std::lock_guard<std::mutex> lk(s.pub->mu);
        s.pub->chunks.push_back(chunk);
    }
    s.pub->cv.notify_one();
}

// ---------------------------------------------------------------------------
// Consumer helpers
// ---------------------------------------------------------------------------

GenerationResult gen_slot_result(const std::shared_ptr<GenSlot> &slot, uint64_t timeout_ms)
{
    std::unique_lock<std::mutex> lk(slot->mu);
    if (timeout_ms == 0) {
        slot->cv.wait(lk, [&] { return slot->done; });
        return slot->result;
    }
    if (slot->cv.wait_for(lk, std::chrono::milliseconds(timeout_ms), [&] { return slot->done; })) {
        return slot->result;
    }
    slot->cancel();
    GenerationResult res;
    res.prompt_tokens = slot->prompt_ids.size();
    res.finish_reason = "timeout";
    return res;
}

void gen_slot_stream(const std::shared_ptr<GenSlot> &slot, httplib::DataSink &sink, bool close_sink)
{
    for (;;) {
        std::vector<std::string> ready;
        bool done;
        {
            std::unique_lock<std::mutex> lk(slot->mu);
            slot->cv.wait(lk, [&] { return slot->done || !slot->chunks.empty(); });
            ready.assign(slot->chunks.begin(), slot->chunks.end());
            slot->chunks.clear();
            done = slot->done && slot->chunks.empty();
        }
        for (const auto &chunk : ready) {
            if (!sink.write(chunk.data(), chunk.size())) {
                slot->cancel();  // client went away — stop burning compute
                return;
            }
        }
        if (done) {
            if (close_sink && sink.done) sink.done();
            return;
        }
    }
}

}  // namespace serius::server
