// Prompt building, generation and SSE streaming helpers for the HTTP
// server — split from server.cpp. Internal helpers shared with the routes
// are declared in server_internal.h.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <deque>
#include <queue>
#include <random>
#include <unordered_set>

#include "../autograd/engine.h"
#include "../transformer/model.h"
#include "server_internal.h"

namespace serius {
namespace server {

/// j.value(key, "") throws nlohmann::json::type_error when the key holds a
/// non-string JSON type (e.g. {"role": 42}). Tolerate it as the fallback —
/// prompt-building helpers must never turn a malformed message into a 500.
static std::string json_str_or(const nlohmann::json &j, const char *key, const std::string &fallback)
{
    const auto it = j.find(key);
    if (it == j.end() || it->is_null()) {
        return fallback;
    }
    try {
        return it->get<std::string>();
    }
    catch (const nlohmann::json::exception &) {
        return fallback;
    }
}

/// Decode one UTF-8 sequence at p[0..n).
/// Returns the sequence length (1-4) when valid and complete, 0 when invalid,
/// and -1 when the sequence is truncated by the end of the buffer but all
/// present bytes are valid continuations (may complete with more input).
int utf8_seq_len(const char *p, size_t n)
{
    const auto u = reinterpret_cast<const unsigned char *>(p);
    if (n == 0) {
        return 0;
    }
    size_t len;
    uint32_t cp;
    if (u[0] < 0x80) {
        return 1;
    }
    if ((u[0] & 0xE0) == 0xC0) {
        len = 2;
        cp = u[0] & 0x1F;
    } else if ((u[0] & 0xF0) == 0xE0) {
        len = 3;
        cp = u[0] & 0x0F;
    } else if ((u[0] & 0xF8) == 0xF0) {
        len = 4;
        cp = u[0] & 0x07;
    } else {
        return 0;
    }
    if (n < len) {
        for (size_t j = 1; j < n; ++j) {
            if ((u[j] & 0xC0) != 0x80) {
                return 0;
            }
        }
        return -1;
    }
    for (size_t j = 1; j < len; ++j) {
        if ((u[j] & 0xC0) != 0x80) {
            return 0;
        }
        cp = (cp << 6) | (u[j] & 0x3F);
    }
    if ((len == 2 && cp < 0x80) || (len == 3 && cp < 0x800) || (len == 4 && cp < 0x10000) || cp > 0x10FFFF ||
        (cp >= 0xD800 && cp <= 0xDFFF)) {
        return 0;
    }
    return static_cast<int>(len);
}

/// Replace every invalid UTF-8 byte sequence with U+FFFD so the result is
/// always valid UTF-8 (required by nlohmann::json serialization).
std::string sanitize_utf8(const std::string &s)
{
    std::string out;
    out.reserve(s.size());
    size_t i = 0;
    while (i < s.size()) {
        const int l = utf8_seq_len(s.data() + i, s.size() - i);
        if (l > 0) {
            out.append(s, i, static_cast<size_t>(l));
            i += static_cast<size_t>(l);
        } else {
            out += "\xEF\xBF\xBD";
            ++i;
        }
    }
    return out;
}

/// Streaming variant: emit the longest prefix of `pending` made of complete
/// UTF-8 characters (invalid bytes become U+FFFD), keeping a possibly
/// incomplete trailing sequence in `pending` for the next call.
std::string utf8_stream_emit(std::string &pending)
{
    std::string out;
    size_t i = 0;
    while (i < pending.size()) {
        const int l = utf8_seq_len(pending.data() + i, pending.size() - i);
        if (l == -1) {
            break;
        }
        if (l == 0) {
            out += "\xEF\xBF\xBD";
            ++i;
            continue;
        }
        out.append(pending, i, static_cast<size_t>(l));
        i += static_cast<size_t>(l);
    }
    pending.erase(0, i);
    return out;
}

/// Flush any bytes still held back by utf8_stream_emit at end of stream.
std::string utf8_stream_flush(std::string &pending)
{
    return sanitize_utf8(pending);
}

/// Bounded variant of utf8_stream_emit: emits complete UTF-8 characters only
/// while they fit within the first `max_bytes` of `pending`. Used by the
/// stop-sequence holdback so a potential stop match is never partially sent.
std::string utf8_stream_emit_n(std::string &pending, size_t max_bytes)
{
    std::string out;
    size_t i = 0;
    while (i < pending.size() && i < max_bytes) {
        const int l = utf8_seq_len(pending.data() + i, pending.size() - i);
        if (l <= 0) {
            break;
        }
        if (i + static_cast<size_t>(l) > max_bytes) {
            break;
        }
        out.append(pending, i, static_cast<size_t>(l));
        i += static_cast<size_t>(l);
    }
    pending.erase(0, i);
    return out;
}

/// Byte offset of the earliest stop-sequence match in `text`, or npos.
/// Empty sequences are ignored (OpenAI treats "" as no stop).
size_t find_stop_seq(const std::string &text, const std::vector<std::string> &stops)
{
    size_t best = std::string::npos;
    for (const auto &s : stops) {
        if (s.empty()) {
            continue;
        }
        const size_t p = text.find(s);
        if (p != std::string::npos && p < best) {
            best = p;
        }
    }
    return best;
}

/// Parse the OpenAI "stop" field: string or array of strings.
std::vector<std::string> parse_stop_field(const nlohmann::json &body, bool &types_ok)
{
    std::vector<std::string> out;
    const auto it = body.find("stop");
    if (it == body.end() || it->is_null()) {
        return out;
    }
    if (it->is_string()) {
        out.push_back(it->get<std::string>());
        return out;
    }
    if (it->is_array()) {
        for (const auto &v : *it) {
            if (!v.is_string()) {
                types_ok = false;
                return {};
            }
            out.push_back(v.get<std::string>());
        }
        return out;
    }
    types_ok = false;
    return {};
}

std::string extract_user_prompt(const nlohmann::json &body)
{
    const auto messages = body.value("messages", nlohmann::json::array());
    if (!messages.is_array()) {
        return json_str_or(body, "prompt", "Serius API is running. Load a model to get real completions.");
    }

    std::string last_user_text;
    for (const auto &msg : messages) {
        if (!msg.is_object()) {
            continue;
        }

        const std::string role = json_str_or(msg, "role", "");
        if (role == "user") {
            const auto content = msg.value("content", nlohmann::json());
            if (content.is_string()) {
                last_user_text = content.get<std::string>();
            }
        }
    }

    if (!last_user_text.empty()) {
        return last_user_text;
    }

    for (const auto &msg : messages) {
        if (!msg.is_object()) {
            continue;
        }

        const auto content = msg.value("content", nlohmann::json());
        if (content.is_string()) {
            const std::string candidate = content.get<std::string>();
            if (!candidate.empty()) {
                return candidate;
            }
        }
    }

    return json_str_or(body, "prompt", "Serius API is running. Load a model to get real completions.");
}

/// Extract plain text from a chat message content field (string or array of
/// content parts like OpenAI's [{"type":"text","text":"..."}]).
std::string message_text(const nlohmann::json &msg)
{
    const auto content = msg.value("content", nlohmann::json());
    if (content.is_string()) {
        return content.get<std::string>();
    }
    if (content.is_array()) {
        std::string out;
        for (const auto &part : content) {
            if (part.is_object() && json_str_or(part, "type", "") == "text") {
                out += json_str_or(part, "text", "");
            }
        }
        return out;
    }
    return "";
}

/// EOS_ID==2 is the GPT-2/LLaMA convention; GGUF models carry their real
/// eos in the tokenizer (Qwen ends on <|im_end|>, where id 2 is a normal
/// token). The <|im_end|> string check is kept as a safety net for ChatML
/// models whose metadata eos differs.
bool is_stop_token(const BPETokenizer &tokenizer, int next_id, const std::string &tok_str)
{
    return next_id == static_cast<int>(tokenizer.eos_id()) || tok_str == "<|im_end|>";
}

/// OpenAI frequency/presence penalty applied in place to the last logits
/// row: subtract `freq * count` plus `presence` once per token that already
/// appears in the text so far (prompt + generated). Positive values
/// discourage repetition; negative encourage it.
void apply_openai_penalties(core::Tensor &logits, const std::vector<float> &counts, float frequency_penalty,
                            float presence_penalty)
{
    const size_t vocab = logits.shape().back();
    const size_t rows = logits.size() / vocab;
    float *d = logits.data();
    float *row = d + (rows - 1) * vocab;
    const size_t n = std::min(vocab, counts.size());
    for (size_t i = 0; i < n; ++i) {
        const float c = counts[i];
        if (c > 0.0f) {
            row[i] -= frequency_penalty * c + presence_penalty;
        }
    }
}

/// Sample the next token honoring penalties and grammar constraints: when
/// a JsonSchemaDecoder is active its mask is applied first (forcing CPU
/// logits — GPU candidate sampling cannot see the mask), then OpenAI
/// penalties are applied in place before sampler.sample().
int sample_next_token(const infer::Sampler &sampler, core::Tensor &logits, const std::vector<float> *counts,
                      float frequency_penalty, float presence_penalty, infer::JsonSchemaDecoder *grammar)
{
    const bool grammar_on = grammar != nullptr && grammar->active();
    if (grammar_on) {
        grammar->mask_logits(logits);
    }
    if (counts != nullptr) {
        apply_openai_penalties(logits, *counts, frequency_penalty, presence_penalty);
        return sampler.sample(logits);
    }
    int id = 0;
    if (!grammar_on && infer::sample_gpu_candidates(logits, 0, sampler, id)) {
        return id;
    }
    return sampler.sample(logits);
}

/// Logprob of `chosen` under the temperature-scaled softmax of the last
/// logits row, plus the `top_k` most likely tokens. `logits` must already
/// carry any sampling penalties (they are applied in place upstream). The
/// distribution is the full-vocab softmax — top_k/top_p truncation of the
/// sampler is not reflected (documented approximation, matches what most
/// OpenAI-compatible servers report).
TokenLogprob make_logprob_entry(const core::Tensor &logits, int chosen, int top_k, float temperature,
                                BPETokenizer &tokenizer)
{
    TokenLogprob e;
    const size_t vocab = logits.shape().back();
    const size_t rows = logits.size() / vocab;
    const float *row = logits.data() + (rows - 1) * vocab;
    const float inv_t = temperature > 0.0f ? 1.0f / temperature : 1.0f;

    float mx = -INFINITY;
    for (size_t i = 0; i < vocab; ++i) {
        mx = std::max(mx, row[i] * inv_t);
    }
    double sum = 0.0;
    for (size_t i = 0; i < vocab; ++i) {
        sum += std::exp(static_cast<double>(row[i] * inv_t) - mx);
    }
    const float lse = mx + static_cast<float>(std::log(sum));

    auto decode_bytes = [&](int id) {
        std::string s = tokenizer.decode({static_cast<TokenId>(id)});
        std::vector<int> b;
        b.reserve(s.size());
        for (unsigned char c : s) {
            b.push_back(static_cast<int>(c));
        }
        return std::make_pair(std::move(s), std::move(b));
    };

    if (chosen >= 0 && static_cast<size_t>(chosen) < vocab) {
        e.logprob = row[chosen] * inv_t - lse;
        auto [s, b] = decode_bytes(chosen);
        e.token = std::move(s);
        e.bytes = std::move(b);
    }

    if (top_k > 0) {
        // Min-heap of (scaled_logit, idx): keeps the top_k best seen so far.
        using Item = std::pair<float, int>;
        std::priority_queue<Item, std::vector<Item>, std::greater<Item>> heap;
        for (size_t i = 0; i < vocab; ++i) {
            const float v = row[i] * inv_t;
            if (static_cast<int>(heap.size()) < top_k) {
                heap.emplace(v, static_cast<int>(i));
            } else if (v > heap.top().first) {
                heap.pop();
                heap.emplace(v, static_cast<int>(i));
            }
        }
        std::vector<Item> top;
        top.reserve(heap.size());
        while (!heap.empty()) {
            top.push_back(heap.top());
            heap.pop();
        }
        std::sort(top.begin(), top.end(), [](const Item &a, const Item &b) { return a.first > b.first; });
        e.top_logprobs.reserve(top.size());
        for (const auto &[v, idx] : top) {
            TokenLogprobAlt alt;
            alt.logprob = v - lse;
            auto [s, b] = decode_bytes(idx);
            alt.token = std::move(s);
            alt.bytes = std::move(b);
            e.top_logprobs.push_back(std::move(alt));
        }
    }
    return e;
}

/// OpenAI `logprobs.content[]` item: {token, bytes, logprob, top_logprobs}.
nlohmann::json logprob_entry_to_json(const TokenLogprob &e)
{
    nlohmann::json j = {{"token", e.token}, {"bytes", e.bytes}, {"logprob", e.logprob}};
    if (!e.top_logprobs.empty()) {
        nlohmann::json top = nlohmann::json::array();
        for (const auto &alt : e.top_logprobs) {
            top.push_back({{"token", alt.token}, {"bytes", alt.bytes}, {"logprob", alt.logprob}});
        }
        j["top_logprobs"] = std::move(top);
    }
    return j;
}

size_t common_prefix_len(const std::vector<TokenId> &a, const std::vector<TokenId> &b)
{
    const size_t n = std::min(a.size(), b.size());
    size_t i = 0;
    while (i < n && a[i] == b[i]) {
        ++i;
    }
    return i;
}

bool parse_response_format(const nlohmann::json &body, ResponseFormat &out, std::string &err)
{
    const auto it = body.find("response_format");
    if (it == body.end() || it->is_null()) {
        return true;
    }
    if (!it->is_object()) {
        err = "response_format must be an object";
        return false;
    }
    const std::string type = it->value("type", "");
    if (type.empty() || type == "text") {
        return true;
    }
    if (type == "json_object") {
        out.kind = ResponseFormat::Kind::JsonObject;
        out.hint = "Respond with a valid JSON object only. No markdown fences, no explanations.";
        out.schema = {{"type", "object"}};
        return true;
    }
    if (type == "json_schema") {
        const auto js = it->find("json_schema");
        if (js == it->end() || !js->is_object()) {
            err = "response_format.json_schema is required for type json_schema";
            return false;
        }
        out.kind = ResponseFormat::Kind::JsonSchema;
        out.hint = "Respond with a JSON value conforming to this JSON Schema: " + js->dump() +
                   ". Output only the JSON — no markdown fences, no explanations.";
        // OpenAI shape: {"name": ..., "schema": {...}, "strict": ...}.
        // Accept a bare schema object too (lenient).
        if (const auto s = js->find("schema"); s != js->end() && s->is_object()) {
            out.schema = *s;
        } else if (!js->contains("name") && !js->contains("strict")) {
            out.schema = *js;
        }
        return true;
    }
    err = "unsupported response_format type: " + type;
    return false;
}

std::string prompt_with_response_format(const nlohmann::json &body, bool chatml, const ResponseFormat &rf)
{
    if (rf.kind == ResponseFormat::Kind::None) {
        return build_chat_prompt(body, chatml);
    }
    const auto messages = body.find("messages");
    if (chatml && messages != body.end() && messages->is_array() && !messages->empty()) {
        // Inject the JSON instruction as a leading system turn so it shapes
        // the whole transcript instead of trailing the open assistant turn.
        nlohmann::json eff = body;
        eff["messages"] = *messages;
        eff["messages"].insert(eff["messages"].begin(),
                               nlohmann::json::object({{"role", "system"}, {"content", rf.hint}}));
        return build_chat_prompt(eff, chatml);
    }
    return build_chat_prompt(body, chatml) + "\n" + rf.hint;
}

bool json_output_valid(const std::string &text, bool require_object)
{
    std::string t = text;
    // Strip a leading/trailing markdown fence (```json ... ```) — small
    // models emit it even when told not to.
    const auto first = t.find_first_not_of(" \t\n\r");
    if (first == std::string::npos) {
        return false;
    }
    t = t.substr(first);
    if (t.rfind("```", 0) == 0) {
        const auto nl = t.find('\n');
        if (nl != std::string::npos) {
            t = t.substr(nl + 1);
        }
        const auto close = t.rfind("```");
        if (close != std::string::npos) {
            t = t.substr(0, close);
        }
    }
    const auto last = t.find_last_not_of(" \t\n\r");
    if (last == std::string::npos) {
        return false;
    }
    t = t.substr(0, last + 1);
    try {
        const nlohmann::json j = nlohmann::json::parse(t);
        return !require_object || j.is_object();
    }
    catch (const nlohmann::json::exception &) {
        return false;
    }
}

std::string json_retry_suffix(bool chatml)
{
    if (chatml) {
        return "<|im_end|>\n<|im_start|>user\nYour previous response was not valid JSON. "
               "Respond with valid JSON only.<|im_end|>\n<|im_start|>assistant\n";
    }
    return "\n\nYour previous response was not valid JSON. Respond with valid JSON only:";
}

/// Truncate every layer's KV cache to `len` entries. Entries beyond `len`
/// are simply ignored — attention only reads [0, current_len).
void truncate_kv_cache(infer::KVCache &cache, size_t len)
{
    for (auto &layer : cache.layers) {
        layer.current_len = len;
    }
}

/// Prefill `ids` into `cache`, reusing the longest prefix already present
/// (tracked via `kv_ids`, the token sequence the cache currently holds).
/// Fresh prompts go through the batched prefill; suffixes go through the
/// chunked continuation prefill on GPU full-offload models (attention
/// covers the cached prefix), or per-token decode as the fallback — the
/// single-token path dispatches to the CUDA decode graph.
/// Returns the logits row for the last prompt position.
core::Tensor prefill_llama(const model::LLaMAModel &model, const std::vector<TokenId> &ids, infer::KVCache &cache,
                           std::vector<TokenId> *kv_ids)
{
    size_t prefix = 0;
    if (kv_ids && !kv_ids->empty() && !cache.layers.empty()) {
        prefix = common_prefix_len(ids, *kv_ids);
    }
    // Always forward at least the last prompt token: its logits are needed
    // to sample the first generated token, and they are not stored.
    const size_t start = std::min(prefix, ids.size() - 1);
    const size_t suffix = ids.size() - start;

    auto forward_all_batched = [&]() -> core::Tensor {
        core::Tensor ids_t({ids.size()});
        for (size_t i = 0; i < ids.size(); ++i) {
            ids_t[i] = static_cast<float>(ids[i]);
        }
        return infer::llama_forward_inference_last(model, ids_t, &cache);
    };

    // Fresh prompt: full batched prefill (CUDA on GPU models).
    if (start == 0 && ids.size() > 8) {
        truncate_kv_cache(cache, 0);
        return forward_all_batched();
    }

    truncate_kv_cache(cache, start);

    // Continuation with a reused prefix: chunked GPU prefill forwards the
    // suffix while attending to the cached KV — far cheaper than per-token
    // decode (~3ms/token under the CUDA graph) for anything but tiny
    // suffixes, and it preserves the prefix reuse that re-prefilling would
    // waste. Returns empty on CPU/partial-offload models.
    if (suffix >= 32) {
        core::Tensor suffix_ids({suffix});
        for (size_t i = 0; i < suffix; ++i) {
            suffix_ids[i] = static_cast<float>(ids[start + i]);
        }
        core::Tensor logits = infer::llama_forward_prefill_continue_last(model, suffix_ids, &cache);
        if (logits.size() > 0) {
            return logits;
        }
        // Chunked unavailable: for lopsided prompts (tiny reusable prefix,
        // large suffix) recomputing everything batched still wins over
        // per-token decode.
        if (suffix * 8 > ids.size() && ids.size() > 8) {
            truncate_kv_cache(cache, 0);
            return forward_all_batched();
        }
    }

    core::Tensor last_logits({0});
    for (size_t i = start; i < ids.size(); ++i) {
        last_logits = infer::llama_forward_single_token(model, static_cast<int>(ids[i]), i, &cache);
    }
    return last_logits;
}

bool prompt_exceeds_context(const model::LLaMAModel &model, BPETokenizer &tokenizer, const std::string &prompt,
                            size_t max_new)
{
    const size_t ctx = model.config().max_position_embeddings;
    if (ctx == 0) {
        return false;
    }
    // +1 accounts for the BOS id generate_*/stream_* prepend when missing.
    const size_t prompt_tokens = tokenizer.encode(prompt).size() + 1;
    return prompt_tokens + max_new > ctx;
}

/// Build the full prompt for /v1/chat/completions from the messages array.
/// With chatml=true the whole transcript is rendered as ChatML turns
/// (<|im_start|>role ... <|im_end|>) ending with an open assistant turn, so
/// the model sees system prompt and prior history. Otherwise a plain-text
/// transcript is used. Falls back to the "prompt" field when no usable
/// messages are present.
std::string build_chat_prompt(const nlohmann::json &body, bool chatml)
{
    const auto messages = body.value("messages", nlohmann::json::array());
    if (!messages.is_array() || messages.empty()) {
        return json_str_or(body, "prompt", "Serius API is running. Load a model to get real completions.");
    }

    std::string prompt;
    if (chatml) {
        // ChatML instruct models (SmolLM2, Qwen, ...) are trained with a
        // system turn; without one a small model can collapse to an
        // immediate <|im_end|>. Inject the same default the CLI uses when
        // the caller did not supply a system message.
        bool has_system = false;
        for (const auto &msg : messages) {
            if (msg.is_object() && json_str_or(msg, "role", "") == "system" && !message_text(msg).empty()) {
                has_system = true;
                break;
            }
        }
        if (!has_system) {
            prompt = "<|im_start|>system\nYou are a helpful AI assistant.<|im_end|>\n";
        }
        for (const auto &msg : messages) {
            if (!msg.is_object()) {
                continue;
            }
            const std::string role = json_str_or(msg, "role", "");
            if (role != "system" && role != "user" && role != "assistant") {
                continue;
            }
            const std::string text = message_text(msg);
            if (text.empty()) {
                continue;
            }
            prompt += "<|im_start|>" + role + "\n" + text + "<|im_end|>\n";
        }
        if (!prompt.empty()) {
            prompt += "<|im_start|>assistant\n";
        }
    } else {
        for (const auto &msg : messages) {
            if (!msg.is_object()) {
                continue;
            }
            const std::string role = json_str_or(msg, "role", "");
            const std::string text = message_text(msg);
            if (text.empty()) {
                continue;
            }
            std::string label = role == "system" ? "System" : (role == "assistant" ? "Assistant" : "User");
            prompt += label + ": " + text + "\n";
        }
        if (!prompt.empty()) {
            prompt += "Assistant: ";
        }
    }

    if (prompt.empty()) {
        return json_str_or(body, "prompt", "Serius API is running. Load a model to get real completions.");
    }
    return prompt;
}

GenerationResult generate_llama(const model::LLaMAModel &model, BPETokenizer &tokenizer, const std::string &prompt,
                                size_t max_new_tokens, const infer::Sampler &sampler, infer::KVCache &cache,
                                InferenceMetrics *metrics, std::vector<TokenId> *kv_ids, bool prepend_bos,
                                const std::vector<std::string> &stop, float frequency_penalty, float presence_penalty,
                                int top_logprobs, const nlohmann::json *json_schema)
{
    GenerationResult res;
    std::unique_ptr<infer::JsonSchemaDecoder> grammar;
    if (json_schema != nullptr && json_schema->is_object()) {
        grammar = infer::JsonSchemaDecoder::create(*json_schema, tokenizer);
    }
    std::vector<TokenId> ids = tokenizer.encode(prompt);
    // ChatML prompts already start with <|im_start|>: prepending BOS shifts
    // the whole transcript and instruct models answer with an immediate EOS.
    if (prepend_bos && (ids.empty() || ids[0] != tokenizer.bos_id())) {
        ids.insert(ids.begin(), tokenizer.bos_id());
    }
    res.prompt_tokens = ids.size();

    core::Tensor logits = prefill_llama(model, ids, cache, kv_ids);
    const size_t vocab_size = logits.shape().back();

    const bool penalties_on = frequency_penalty != 0.0f || presence_penalty != 0.0f;
    std::vector<float> tok_counts;
    if (penalties_on) {
        tok_counts.assign(vocab_size, 0.0f);
        for (TokenId id : ids) {
            if (id >= 0 && static_cast<size_t>(id) < vocab_size) {
                tok_counts[static_cast<size_t>(id)] += 1.0f;
            }
        }
    }
    const std::vector<float> *counts_ptr = penalties_on ? &tok_counts : nullptr;
    const bool want_logprobs = top_logprobs >= 0;
    infer::JsonSchemaDecoder *grammar_ptr = grammar.get();

    int next_id = sample_next_token(sampler, logits, counts_ptr, frequency_penalty, presence_penalty, grammar_ptr);
    // Logits that produced next_id, kept for the logprob entry once the
    // token is accepted into the output (stop tokens get no entry).
    core::Tensor cur_logits = std::move(logits);
    bool stopped = false;
    size_t max_stop_len = 0;
    for (const auto &s : stop) {
        max_stop_len = std::max(max_stop_len, s.size());
    }
    for (size_t gen = 0; gen < max_new_tokens; ++gen) {
        std::string tok_str = tokenizer.decode({static_cast<TokenId>(next_id)});
        if (is_stop_token(tokenizer, next_id, tok_str)) {
            stopped = true;
            break;
        }
        res.text += tok_str;
        ++res.completion_tokens;
        if (grammar_ptr) {
            grammar_ptr->accept_text(tok_str);
        }
        if (want_logprobs) {
            res.logprobs.push_back(
                make_logprob_entry(cur_logits, next_id, top_logprobs, sampler.temperature(), tokenizer));
        }
        if (metrics) {
            metrics->on_token_generated(0.0f);
        }
        if (max_stop_len > 0) {
            // A match must end inside the just-appended token (earlier text
            // was already checked), so only the last tok_str+max_stop_len
            // bytes can contain a new match — avoids O(n²) rescans.
            const size_t win = std::min(res.text.size(), tok_str.size() + max_stop_len);
            const size_t woff = res.text.size() - win;
            const size_t sp = find_stop_seq(res.text.substr(woff), stop);
            if (sp != std::string::npos) {
                res.text.resize(woff + sp);
                stopped = true;
                break;
            }
        }

        if (gen + 1 == max_new_tokens) {
            break;
        }

        size_t pos = ids.size();
        ids.push_back(static_cast<TokenId>(next_id));
        if (penalties_on && next_id >= 0 && static_cast<size_t>(next_id) < vocab_size) {
            tok_counts[static_cast<size_t>(next_id)] += 1.0f;
        }
        core::Tensor next_logits = infer::llama_forward_single_token(model, next_id, pos, &cache);
        next_id = sample_next_token(sampler, next_logits, counts_ptr, frequency_penalty, presence_penalty, grammar_ptr);
        cur_logits = std::move(next_logits);
    }
    if (!stopped) {
        res.finish_reason = "length";
    }

    if (kv_ids) {
        *kv_ids = ids;
    }
    res.text = sanitize_utf8(res.text);
    return res;
}

ChatSseFormatter::ChatSseFormatter(std::string req_id, std::string model_name, std::vector<std::string> stop,
                                   bool include_usage, bool want_logprobs, int choice_index, bool emit_done)
    : req_id_(std::move(req_id)),
      model_name_(std::move(model_name)),
      stop_(std::move(stop)),
      include_usage_(include_usage),
      want_logprobs_(want_logprobs),
      choice_index_(choice_index),
      emit_done_(emit_done)
{
    created_ = static_cast<int64_t>(
        std::chrono::duration_cast<std::chrono::seconds>(std::chrono::system_clock::now().time_since_epoch()).count());
    for (const auto &s : stop_) {
        holdback_ = std::max(holdback_, s.size());
    }
}

std::string ChatSseFormatter::intro() const
{
    nlohmann::json j = {{"id", req_id_},
                        {"object", "chat.completion.chunk"},
                        {"created", created_},
                        {"model", model_name_},
                        {"choices",
                         {{{"index", choice_index_}, {"delta", {{"role", "assistant"}}}, {"finish_reason", nullptr}}}}};
    return "data: " + j.dump() + "\n\n";
}

std::string ChatSseFormatter::delta_chunk(const std::string &text)
{
    if (text.empty()) {
        return "";
    }
    nlohmann::json choice = {{"index", choice_index_}, {"delta", {{"content", text}}}, {"finish_reason", nullptr}};
    if (want_logprobs_) {
        nlohmann::json arr = nlohmann::json::array();
        size_t covered = 0;
        while (!lp_pending_.empty() && covered + lp_pending_.front().first.size() <= text.size()) {
            covered += lp_pending_.front().first.size();
            arr.push_back(logprob_entry_to_json(lp_pending_.front().second));
            lp_pending_.pop_front();
        }
        if (!arr.empty()) {
            choice["logprobs"] = {{"content", std::move(arr)}};
        }
    }
    nlohmann::json chunk = {{"id", req_id_},
                            {"object", "chat.completion.chunk"},
                            {"created", created_},
                            {"model", model_name_},
                            {"choices", {choice}}};
    return "data: " + chunk.dump() + "\n\n";
}

std::string ChatSseFormatter::feed(const std::string &tok_str, const TokenLogprob *lp)
{
    pending_ += tok_str;
    ++completion_tokens_;
    if (lp != nullptr) {
        lp_pending_.emplace_back(tok_str, *lp);
    }

    std::string emit;
    if (stop_.empty()) {
        emit = utf8_stream_emit(pending_);
    } else {
        const size_t sp = find_stop_seq(pending_, stop_);
        if (sp != std::string::npos) {
            pending_.resize(sp);  // drop the match and everything after it
            stopped_ = true;
            // Drop logprob entries whose token text was truncated away;
            // keep only entries fully inside the kept prefix.
            size_t kept = 0;
            auto it = lp_pending_.begin();
            while (it != lp_pending_.end() && kept + it->first.size() <= sp) {
                kept += it->first.size();
                ++it;
            }
            lp_pending_.erase(it, lp_pending_.end());
            emit = utf8_stream_emit(pending_);
            return delta_chunk(emit);
        }
        // Holdback: never emit the last `holdback_` bytes while stop is
        // active, so a match can never be partially sent.
        const size_t emit_limit = pending_.size() > holdback_ ? pending_.size() - holdback_ : 0;
        emit = utf8_stream_emit_n(pending_, emit_limit);
    }
    return delta_chunk(emit);
}

std::string ChatSseFormatter::finish(const char *finish_reason, size_t prompt_tokens)
{
    std::string out = delta_chunk(utf8_stream_flush(pending_));

    nlohmann::json stop_chunk = {
        {"id", req_id_},
        {"object", "chat.completion.chunk"},
        {"created", created_},
        {"model", model_name_},
        {"choices", {{{"index", choice_index_}, {"delta", nlohmann::json::object()}, {"finish_reason", finish_reason}}}}};
    out += "data: " + stop_chunk.dump() + "\n\n";

    if (include_usage_) {
        nlohmann::json usage_chunk = {{"id", req_id_},
                                      {"object", "chat.completion.chunk"},
                                      {"created", created_},
                                      {"model", model_name_},
                                      {"choices", nlohmann::json::array()},
                                      {"usage",
                                       {{"prompt_tokens", prompt_tokens},
                                        {"completion_tokens", completion_tokens_},
                                        {"total_tokens", prompt_tokens + completion_tokens_}}}};
        out += "data: " + usage_chunk.dump() + "\n\n";
    }
    if (emit_done_) {
        out += "data: [DONE]\n\n";
    }
    return out;
}

void stream_llama(const model::LLaMAModel &model, BPETokenizer &tokenizer, const std::string &prompt,
                  size_t max_new_tokens, const infer::Sampler &sampler, infer::KVCache &cache,
                  const std::string &req_id, const std::string &model_name, httplib::DataSink &sink,
                  InferenceMetrics *metrics, std::vector<TokenId> *kv_ids, bool prepend_bos,
                  const std::vector<std::string> &stop, bool include_usage, float frequency_penalty,
                  float presence_penalty, int top_logprobs, const nlohmann::json *json_schema, int choice_index,
                  bool emit_done, size_t *out_prompt_tokens, size_t *out_completion_tokens)
{
    std::unique_ptr<infer::JsonSchemaDecoder> grammar;
    if (json_schema != nullptr && json_schema->is_object()) {
        grammar = infer::JsonSchemaDecoder::create(*json_schema, tokenizer);
    }
    infer::JsonSchemaDecoder *grammar_ptr = grammar.get();

    std::vector<TokenId> ids = tokenizer.encode(prompt);
    if (prepend_bos && (ids.empty() || ids[0] != tokenizer.bos_id())) {
        ids.insert(ids.begin(), tokenizer.bos_id());
    }

    const size_t prompt_tokens = ids.size();
    core::Tensor logits = prefill_llama(model, ids, cache, kv_ids);
    const size_t vocab_size = logits.shape().back();

    const bool penalties_on = frequency_penalty != 0.0f || presence_penalty != 0.0f;
    std::vector<float> tok_counts;
    if (penalties_on) {
        tok_counts.assign(vocab_size, 0.0f);
        for (TokenId id : ids) {
            if (id >= 0 && static_cast<size_t>(id) < vocab_size) {
                tok_counts[static_cast<size_t>(id)] += 1.0f;
            }
        }
    }
    const std::vector<float> *counts_ptr = penalties_on ? &tok_counts : nullptr;
    const bool want_logprobs = top_logprobs >= 0;

    ChatSseFormatter fmt(req_id, model_name, stop, include_usage, want_logprobs, choice_index, emit_done);
    {
        const std::string intro_str = fmt.intro();
        sink.write(intro_str.data(), intro_str.size());
    }

    int next_id = sample_next_token(sampler, logits, counts_ptr, frequency_penalty, presence_penalty, grammar_ptr);
    core::Tensor cur_logits = std::move(logits);

    bool stopped = false;
    for (size_t gen = 0; gen < max_new_tokens; ++gen) {
        if (sink.is_writable && !sink.is_writable()) {
            break;
        }

        std::string tok_str = tokenizer.decode({static_cast<TokenId>(next_id)});
        if (is_stop_token(tokenizer, next_id, tok_str)) {
            stopped = true;
            break;
        }
        if (grammar_ptr) {
            grammar_ptr->accept_text(tok_str);
        }
        if (metrics) {
            metrics->on_token_generated(0.0f);
        }

        TokenLogprob lp_storage;
        const TokenLogprob *lp_ptr = nullptr;
        if (want_logprobs) {
            lp_storage = make_logprob_entry(cur_logits, next_id, top_logprobs, sampler.temperature(), tokenizer);
            lp_ptr = &lp_storage;
        }
        const std::string chunk = fmt.feed(tok_str, lp_ptr);
        if (!chunk.empty()) {
            sink.write(chunk.data(), chunk.size());
        }
        if (fmt.stopped()) {
            stopped = true;
            break;
        }

        if (gen + 1 == max_new_tokens) {
            break;
        }

        size_t pos = ids.size();
        ids.push_back(static_cast<TokenId>(next_id));
        if (penalties_on && next_id >= 0 && static_cast<size_t>(next_id) < vocab_size) {
            tok_counts[static_cast<size_t>(next_id)] += 1.0f;
        }
        core::Tensor next_logits = infer::llama_forward_single_token(model, next_id, pos, &cache);
        next_id = sample_next_token(sampler, next_logits, counts_ptr, frequency_penalty, presence_penalty, grammar_ptr);
        cur_logits = std::move(next_logits);
    }

    const std::string tail_str = fmt.finish(stopped ? "stop" : "length", prompt_tokens);
    sink.write(tail_str.data(), tail_str.size());

    if (out_prompt_tokens) *out_prompt_tokens = prompt_tokens;
    if (out_completion_tokens) *out_completion_tokens = fmt.completion_tokens();
    if (kv_ids) {
        *kv_ids = ids;
    }
}

GenerationResult generate_transformer(const model::TransformerModel &model, BPETokenizer &tokenizer,
                                      const std::string &prompt, size_t max_new_tokens, const infer::Sampler &sampler,
                                      InferenceMetrics *metrics)
{
    GenerationResult res;
    std::vector<TokenId> ids = tokenizer.encode(prompt);
    if (ids.empty()) {
        ids.push_back(tokenizer.bos_id());
    }
    res.prompt_tokens = ids.size();

    std::unordered_set<core::autograd::Node *> params;
    for (core::autograd::Node *p : model.parameters()) {
        if (p) params.insert(p);
    }

    bool stopped = false;
    for (size_t gen = 0; gen < max_new_tokens; ++gen) {
        core::Tensor input_tensor({ids.size()});
        for (size_t i = 0; i < ids.size(); ++i) {
            input_tensor[i] = static_cast<float>(ids[i]);
        }

        // Heap-allocated: the graph stores this pointer as a child of the
        // embedding node, so it must be freed together with the graph (a
        // stack Node would dangle inside the leaked graph).
        auto *input_node = new core::autograd::Node(input_tensor, false);
        core::autograd::Node *logits_node = model.forward(input_node);
        const core::Tensor &logits = logits_node->data;

        size_t vocab_size = logits.shape().back();
        size_t last_row = logits.shape()[0] - 1;
        core::Tensor last_logits({vocab_size});
        const float *src = logits.data() + (last_row * vocab_size);
        for (size_t i = 0; i < vocab_size; ++i) {
            last_logits[i] = src[i];
        }
        core::autograd::free_graph(logits_node, params);

        int next_id = sampler.sample(last_logits);
        std::string tok_str = tokenizer.decode({static_cast<TokenId>(next_id)});
        if (is_stop_token(tokenizer, next_id, tok_str)) {
            stopped = true;
            break;
        }

        res.text += tok_str;
        ++res.completion_tokens;
        if (metrics) {
            metrics->on_token_generated(0.0f);
        }

        ids.push_back(static_cast<TokenId>(next_id));
    }
    if (!stopped) {
        res.finish_reason = "length";
    }

    res.text = sanitize_utf8(res.text);
    return res;
}

void stream_transformer(const model::TransformerModel &model, BPETokenizer &tokenizer, const std::string &prompt,
                        size_t max_new_tokens, const infer::Sampler &sampler, const std::string &req_id,
                        const std::string &model_name, httplib::DataSink &sink, InferenceMetrics *metrics)
{
    std::vector<TokenId> ids = tokenizer.encode(prompt);
    if (ids.empty()) {
        ids.push_back(tokenizer.bos_id());
    }

    const auto created = static_cast<int64_t>(
        std::chrono::duration_cast<std::chrono::seconds>(std::chrono::system_clock::now().time_since_epoch()).count());

    nlohmann::json intro = {
        {"id", req_id},
        {"object", "chat.completion.chunk"},
        {"created", created},
        {"model", model_name},
        {"choices", {{{"index", 0}, {"delta", {{"role", "assistant"}}}, {"finish_reason", nullptr}}}}};
    std::string intro_str = "data: " + intro.dump() + "\n\n";
    sink.write(intro_str.data(), intro_str.size());

    std::unordered_set<core::autograd::Node *> params;
    for (core::autograd::Node *p : model.parameters()) {
        if (p) params.insert(p);
    }

    std::string pending;
    bool stopped = false;
    for (size_t gen = 0; gen < max_new_tokens; ++gen) {
        if (sink.is_writable && !sink.is_writable()) {
            break;
        }

        core::Tensor input_tensor({ids.size()});
        for (size_t i = 0; i < ids.size(); ++i) {
            input_tensor[i] = static_cast<float>(ids[i]);
        }

        auto *input_node = new core::autograd::Node(input_tensor, false);
        core::autograd::Node *logits_node = model.forward(input_node);
        const core::Tensor &logits = logits_node->data;

        size_t vocab_size = logits.shape().back();
        size_t last_row = logits.shape()[0] - 1;
        core::Tensor last_logits({vocab_size});
        const float *src = logits.data() + (last_row * vocab_size);
        for (size_t i = 0; i < vocab_size; ++i) {
            last_logits[i] = src[i];
        }
        core::autograd::free_graph(logits_node, params);

        int next_id = sampler.sample(last_logits);
        std::string tok_str = tokenizer.decode({static_cast<TokenId>(next_id)});
        if (is_stop_token(tokenizer, next_id, tok_str)) {
            stopped = true;
            break;
        }
        if (metrics) {
            metrics->on_token_generated(0.0f);
        }

        pending += tok_str;
        std::string emit = utf8_stream_emit(pending);
        if (!emit.empty()) {
            nlohmann::json chunk = {
                {"id", req_id},
                {"object", "chat.completion.chunk"},
                {"created", created},
                {"model", model_name},
                {"choices", {{{"index", 0}, {"delta", {{"content", emit}}}, {"finish_reason", nullptr}}}}};
            std::string chunk_str = "data: " + chunk.dump() + "\n\n";
            sink.write(chunk_str.data(), chunk_str.size());
        }

        ids.push_back(static_cast<TokenId>(next_id));
    }

    const std::string tail = utf8_stream_flush(pending);
    if (!tail.empty()) {
        nlohmann::json tail_chunk = {
            {"id", req_id},
            {"object", "chat.completion.chunk"},
            {"created", created},
            {"model", model_name},
            {"choices", {{{"index", 0}, {"delta", {{"content", tail}}}, {"finish_reason", nullptr}}}}};
        std::string tail_str = "data: " + tail_chunk.dump() + "\n\n";
        sink.write(tail_str.data(), tail_str.size());
    }

    const char *finish = stopped ? "stop" : "length";
    nlohmann::json stop_chunk = {
        {"id", req_id},
        {"object", "chat.completion.chunk"},
        {"created", created},
        {"model", model_name},
        {"choices", {{{"index", 0}, {"delta", nlohmann::json::object()}, {"finish_reason", finish}}}}};
    std::string stop_str = "data: " + stop_chunk.dump() + "\n\n";
    sink.write(stop_str.data(), stop_str.size());

    const std::string done_str = "data: [DONE]\n\n";
    sink.write(done_str.data(), done_str.size());
}

GenerationResult fallback_generation(const std::string &prompt)
{
    GenerationResult res;
    res.prompt_tokens = 0;
    res.completion_tokens = 1;
    res.text = prompt.empty() ? "Serius API is running. Load a model to get live completions." : prompt;
    return res;
}

void stream_fallback(const std::string &content, const std::string &req_id, const std::string &model_name,
                     httplib::DataSink &sink)
{
    const auto created = static_cast<int64_t>(
        std::chrono::duration_cast<std::chrono::seconds>(std::chrono::system_clock::now().time_since_epoch()).count());

    nlohmann::json intro = {
        {"id", req_id},
        {"object", "chat.completion.chunk"},
        {"created", created},
        {"model", model_name},
        {"choices", {{{"index", 0}, {"delta", {{"role", "assistant"}}}, {"finish_reason", nullptr}}}}};
    std::string s1 = "data: " + intro.dump() + "\n\n";
    sink.write(s1.data(), s1.size());

    nlohmann::json chunk = {
        {"id", req_id},
        {"object", "chat.completion.chunk"},
        {"created", created},
        {"model", model_name},
        {"choices", {{{"index", 0}, {"delta", {{"content", content}}}, {"finish_reason", nullptr}}}}};
    std::string s2 = "data: " + chunk.dump() + "\n\n";
    sink.write(s2.data(), s2.size());

    nlohmann::json stop_chunk = {
        {"id", req_id},
        {"object", "chat.completion.chunk"},
        {"created", created},
        {"model", model_name},
        {"choices", {{{"index", 0}, {"delta", nlohmann::json::object()}, {"finish_reason", "stop"}}}}};
    std::string s3 = "data: " + stop_chunk.dump() + "\n\n";
    sink.write(s3.data(), s3.size());

    const std::string done_str = "data: [DONE]\n\n";
    sink.write(done_str.data(), done_str.size());
}

}  // namespace server
}  // namespace serius
